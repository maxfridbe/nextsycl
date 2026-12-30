// l3-vis-ref: llama.cpp-xylo (mtmd's ling3vl tower + the bailingmoe3 graph) as the ling3 engine's vision parity reference,
// CPU only. Written against llama.cpp's public API (include/llama.h, tools/mtmd/mtmd.h, mtmd-helper.h, common/) and built
// beside the checkout, never inside it (reference/ling3/l3-vis-ref.sh).
//
//   l3v_jobs=jobs.txt [l3v_tower_only=1] [NS_DUMP_RE=...] llama-l3-vis-ref -m <shard 1> --mmproj mmproj-F16.gguf \
//     --device none -ngl 0 -t 16 -c 8192 -b 4096 -ub 4096 -fa off
//
// jobs.txt: a line a job, `OUTDIR IMAGE PROMPT GEN` (IMAGE a PNG / JPEG, or - for none; PROMPT a file read as is, special
// tokens parsed, `<__media__>` where the picture goes - mtmd puts <|vision_start|> / <|vision_end|> around it and Ling's
// newline after it; GEN the greedy tokens after the prompt). The model is loaded once for all jobs. Written into OUTDIR:
//   rows.f32 / rows.txt   the picture's rows the projector makes (float32 [positions][n_embd]; positions, nx, ny)
//   tower/*.f32           l3v_tower_re's tensors of the tower's graph (mtmd's cb_eval), shapes in tower/index.tsv
//   tokens.txt            the prompt as the trunk saw it, a line a row: a token id, or 157157 (<|image_pad|>) for a
//                         picture row (nextsycl llm check puts its own picture's cells there)
//   pos.txt               each row's M-RoPE position (t h w)
//   *.f32 / index.tsv     NS_DUMP_RE's tensors of the ONE pass over the whole prompt (text and picture rows in one batch)
//   logits.f32, next.txt  the last row's logits and its top token
//   gen.txt               GEN greedy tokens, each with its top-1 / top-2 logit gap
// l3v_tower_only=1: the text model's vocabulary only (no trunk loaded): rows.f32 and the tower's tensors, nothing else.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    std::string dir;
    std::regex re;
    FILE* index = nullptr;
    int written = 0;
    bool on = false;
    std::map<std::string, int> seen;
};

static bool dump_cb(struct ggml_tensor* t, bool ask, void* user) {
    auto* st = (dump_state*) user;
    if (!st->on || !std::regex_search(t->name, st->re)) return ask ? false : true;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) return true;
    if (!ggml_is_contiguous(t)) {
        LOG_WRN("l3-vis-ref: %s is not contiguous, skipped\n", t->name);
        return true;
    }
    const int64_t n = ggml_nelements(t);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> f(n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(f.data(), raw.data(), n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t*) raw.data(), f.data(), n);
    } else {
        ggml_bf16_to_fp32_row((const ggml_bf16_t*) raw.data(), f.data(), n);
    }
    std::string name = t->name;
    int k = ++st->seen[name];
    if (k > 1) name += "#" + std::to_string(k);
    std::ofstream(st->dir + "/" + name + ".f32", std::ios::binary).write((const char*) f.data(), n * sizeof(float));
    fprintf(st->index, "%s\t%s\t%lld\t%lld\t%lld\t%lld\n", name.c_str(), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
            (long long) t->ne[2], (long long) t->ne[3]);
    fflush(st->index);
    st->written++;
    return true;
}

static void top2(const float* l, int nv, int& best, float& gap) {
    best = 0;
    int second = -1;
    for (int i = 1; i < nv; ++i) {
        if (l[i] > l[best]) {
            second = best;
            best = i;
        } else if (second < 0 || l[i] > l[second]) {
            second = i;
        }
    }
    gap = second < 0 ? 0.0f : l[best] - l[second];
}

static void begin_dump(dump_state& st, const std::string& dir) {
    if (st.index) fclose(st.index);
    st.dir = dir;
    std::string mk = "mkdir -p '" + dir + "'";
    if (system(mk.c_str()) != 0) exit(1);
    st.index = fopen((dir + "/index.tsv").c_str(), "w");
    st.seen.clear();
    st.written = 0;
    st.on = false;
}

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    ggml_time_init();
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD, nullptr)) return 1;
    const char* jobs_path = getenv("l3v_jobs");
    const bool tower_only = getenv("l3v_tower_only") && atoi(getenv("l3v_tower_only")) != 0;
    if (!jobs_path || params.mmproj.path.empty()) {
        fprintf(stderr, "l3v_jobs and --mmproj are required\n");
        return 1;
    }
    dump_state st;
    const char* re = getenv("NS_DUMP_RE");
    st.re = std::regex(re ? re : "^(inp_embd|l_out-[0-9]+|result_norm|result_output)$");
    dump_state tw;
    const char* tre = getenv("l3v_tower_re");
    tw.re = std::regex(tre ? tre : "^$");

    llama_backend_init();
    ggml_backend_load_all();
    llama_model* model = nullptr;
    llama_context* lctx = nullptr;
    common_init_result_ptr init;
    if (tower_only) {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        model = llama_model_load_from_file(params.model.path.c_str(), mp);
    } else {
        params.cb_eval = dump_cb;
        params.cb_eval_user_data = &st;
        params.warmup = false;
        init = common_init_from_params(params);
        model = init->model();
        lctx = init->context();
    }
    if (!model || (!tower_only && !lctx)) {
        LOG_ERR("l3-vis-ref: failed to load the model\n");
        return 1;
    }
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu = false;
    mp.n_threads = params.cpuparams.n_threads;
    mp.image_min_tokens = params.image_min_tokens;
    mp.image_max_tokens = params.image_max_tokens;
    mp.warmup = false;
    mp.cb_eval = dump_cb;
    mp.cb_eval_user_data = &tw;
    mtmd_context* mc = mtmd_init_from_file(params.mmproj.path.c_str(), model, mp);
    if (!mc) {
        LOG_ERR("cannot load %s\n", params.mmproj.path.c_str());
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    // (a vocabulary-only load knows no width: the trunk's 4096, or l3v_n_embd)
    const int n_embd = llama_model_n_embd_inp(model) > 0 ? llama_model_n_embd_inp(model) : (getenv("l3v_n_embd") ? atoi(getenv("l3v_n_embd")) : 4096);

    std::ifstream jf(jobs_path);
    std::string line;
    while (std::getline(jf, line)) {
        std::istringstream ls(line);
        std::string dir, img, pf;
        int ngen = 0;
        if (!(ls >> dir >> img >> pf)) continue;
        ls >> ngen;
        LOG_INF("l3-vis-ref: job %s (picture %s, prompt %s, %d greedy)\n", dir.c_str(), img.c_str(), pf.c_str(), ngen);
        begin_dump(st, dir);
        begin_dump(tw, dir + "/tower");

        std::vector<mtmd_helper_bitmap_wrapper> bms;
        if (img != "-") {
            auto bm = mtmd_helper_bitmap_init_from_file(mc, img.c_str(), false, mtmd_helper_init_opt_default());
            if (!bm.bitmap) {
                LOG_ERR("cannot read %s\n", img.c_str());
                return 1;
            }
            bms.push_back(bm);
        }
        std::ifstream in(pf, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string text = ss.str();
        mtmd_input_text it = { text.c_str(), text.size(), true, true };
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        std::vector<const mtmd_bitmap*> bp;
        for (auto& b : bms) bp.push_back(b.bitmap);
        if (mtmd_tokenize(mc, chunks, &it, bp.data(), bp.size()) != 0) {
            LOG_ERR("tokenize failed\n");
            return 1;
        }
        // the pictures' rows, each chunk's encoded on its own (kept: the batch below reads them)
        std::vector<std::vector<float>> rows(mtmd_input_chunks_size(chunks));
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            tw.on = true;
            const int64_t t0 = ggml_time_us();
            if (mtmd_encode_chunk(mc, c) != 0) {
                LOG_ERR("encode failed\n");
                return 1;
            }
            const int64_t t1 = ggml_time_us();
            tw.on = false;
            const size_t n = mtmd_input_chunk_get_n_tokens(c);
            const float* e = mtmd_get_output_embd(mc);
            rows[i].assign(e, e + n * n_embd);
            const mtmd_image_tokens* itk = mtmd_input_chunk_get_tokens_image(c);
            const int nx = (int) mtmd_image_tokens_get_nx(itk), ny = (int) mtmd_image_tokens_get_ny(itk);
            std::ofstream(dir + "/rows.f32", std::ios::binary).write((const char*) rows[i].data(), rows[i].size() * sizeof(float));
            std::ofstream(dir + "/rows.txt") << n << " " << n_embd << " nx " << nx << " ny " << ny << " positions " << mtmd_input_chunk_get_n_pos(c)
                                             << " encode_ms " << (t1 - t0) / 1000.0 << "\n";
        }
        if (tower_only) {
            mtmd_input_chunks_free(chunks);
            continue;
        }
        // the whole prompt as ONE batch: text rows by id, picture rows by embedding with their M-RoPE positions (t, h, w)
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_batch_ext* batch = llama_batch_ext_init(lctx);
        std::ofstream tf(dir + "/tokens.txt");
        std::ofstream pfo(dir + "/pos.txt");
        llama_pos n_past = 0;
        int32_t last = -1;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0;
                const llama_token* ids = mtmd_input_chunk_get_tokens_text(c, &n);
                for (size_t k = 0; k < n; ++k) {
                    last = llama_batch_ext_add_token(batch, 0, ids[k]);
                    if (last < 0 || !llama_batch_ext_set_pos(batch, last, &n_past)) {
                        LOG_ERR("batch full at %d (-b / -ub)\n", (int) n_past);
                        return 1;
                    }
                    tf << ids[k] << "\n";
                    pfo << n_past << " " << n_past << " " << n_past << "\n";
                    n_past++;
                }
            } else {
                const size_t n = mtmd_input_chunk_get_n_tokens(c);
                std::vector<mtmd_decoder_pos> dp(n);
                mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(c), n_past, dp.data());
                for (size_t k = 0; k < n; ++k) {
                    llama_embd ed = { rows[i].data() + k * n_embd, 1, (size_t) n_embd };
                    last = llama_batch_ext_add_embd(batch, 0, ed);
                    // [t, y, x, z]: y the row (section 1), x the column (section 2), as mtmd-helper sets them
                    llama_pos p[4] = { (llama_pos) dp[k].t, (llama_pos) dp[k].y, (llama_pos) dp[k].x, (llama_pos) dp[k].z };
                    if (last < 0 || !llama_batch_ext_set_pos(batch, last, p)) {
                        LOG_ERR("batch full in a picture (-b / -ub)\n");
                        return 1;
                    }
                    tf << 157157 << "\n";
                    pfo << p[0] << " " << p[1] << " " << p[2] << "\n";
                }
                n_past += mtmd_input_chunk_get_n_pos(c);
            }
        }
        tf.close();
        pfo.close();
        llama_batch_ext_set_output_logits(batch, last, true);
        st.on = true;
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOG_ERR("the prompt's pass failed\n");
            return 1;
        }
        st.on = false;
        const float* logits = llama_get_logits_ith(lctx, -1);
        std::ofstream(dir + "/logits.f32", std::ios::binary).write((const char*) logits, nv * sizeof(float));
        int best;
        float gap;
        top2(logits, nv, best, gap);
        std::ofstream(dir + "/next.txt") << best << "\n";
        std::ofstream gen(dir + "/gen.txt");
        for (int g = 0; g < ngen; ++g) {
            gen << best << "\t" << gap << "\t" << common_token_to_piece(lctx, best) << "\n";
            gen.flush();
            if (llama_vocab_is_eog(vocab, best)) break;
            llama_batch_ext_clear(batch);
            const int32_t ix = llama_batch_ext_add_token(batch, 0, best);
            llama_batch_ext_set_pos(batch, ix, &n_past);
            llama_batch_ext_set_output_logits(batch, ix, true);
            n_past++;
            if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                LOG_ERR("decode failed at %d\n", g);
                return 1;
            }
            top2(llama_get_logits_ith(lctx, -1), nv, best, gap);
        }
        llama_batch_ext_free(batch);
        mtmd_input_chunks_free(chunks);
        LOG_INF("l3-vis-ref: %s done: %d tensors, %d prompt rows, %d greedy tokens\n", dir.c_str(), st.written, (int) n_past, ngen);
    }
    if (st.index) fclose(st.index);
    if (tw.index) fclose(tw.index);
    mtmd_free(mc);
    if (tower_only) llama_model_free(model);
    llama_backend_free();
    return 0;
}
