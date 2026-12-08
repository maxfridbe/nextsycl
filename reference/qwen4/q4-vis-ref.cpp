// q4-vis-ref: llama.cpp (mtmd + the qwen4exp graph) as the qwen4 engine's vision parity reference, CPU only. Written against
// mtmd's public API (tools/mtmd/mtmd.h, mtmd-helper.h) and built beside the llama.cpp checkout (reference/qwen4/q4-vis-ref.sh).
//
//   q4v_ref_dir=out q4v_ref_image=photo.png q4v_ref_prompt=prompt.txt q4v_ref_gen=48 llama-q4-vis-ref -m model.gguf \
//     --mmproj mmproj-F16.gguf --device none -ngl 0 -t 16 -c 8192 -b 2048 -ub 2048 -fa off
//
// The prompt file is read as is, special tokens parsed, `<__media__>` (mtmd's marker) where the picture goes (mtmd wraps the
// picture in <|vision_start|> / <|vision_end|> itself). Written into q4v_ref_dir: rows.f32 (the picture's rows the projector
// makes, float32 [positions][n_embd]) with rows.txt (their shape), logits.f32 (the last prompt position's logits), and gen.txt
// (q4v_ref_gen greedy tokens: the ids and the text, each with its top-1 / top-2 logit gap).
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    ggml_time_init();
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD, nullptr)) {
        return 1;
    }
    const char * dir  = std::getenv("q4v_ref_dir");
    const char * img  = std::getenv("q4v_ref_image");
    const char * pf   = std::getenv("q4v_ref_prompt");
    const int    ngen = std::getenv("q4v_ref_gen") ? std::atoi(std::getenv("q4v_ref_gen")) : 0;
    if (!dir || !img || !pf || params.mmproj.path.empty()) {
        fprintf(stderr, "q4v_ref_dir, q4v_ref_image, q4v_ref_prompt and --mmproj are required\n");
        return 1;
    }
    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    llama_model *   model = init->model();
    llama_context * lctx  = init->context();
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu          = false;
    mp.n_threads        = params.cpuparams.n_threads;
    mp.image_min_tokens = params.image_min_tokens;
    mp.image_max_tokens = params.image_max_tokens;
    mtmd_context * mc = mtmd_init_from_file(params.mmproj.path.c_str(), model, mp);
    if (!mc) {
        fprintf(stderr, "cannot load %s\n", params.mmproj.path.c_str());
        return 1;
    }
    auto bm = mtmd_helper_bitmap_init_from_file(mc, img, false, mtmd_helper_init_opt_default());
    if (!bm.bitmap) {
        fprintf(stderr, "cannot read %s\n", img);
        return 1;
    }
    std::ifstream in(pf);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    mtmd_input_text it = { text.c_str(), text.size(), true, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bms[1] = { bm.bitmap };
    if (mtmd_tokenize(mc, chunks, &it, bms, 1) != 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    const int n_embd = llama_model_n_embd_inp(model);
    // the picture's rows, encoded on their own first
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (mtmd_encode_chunk(mc, c) != 0) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }
        const size_t n = mtmd_input_chunk_get_n_tokens(c);
        std::ofstream(std::string(dir) + "/rows.f32", std::ios::binary).write((const char *) mtmd_get_output_embd(mc), n * n_embd * sizeof(float));
        std::ofstream(std::string(dir) + "/rows.txt") << n << " " << n_embd << " positions " << mtmd_input_chunk_get_n_pos(c) << "\n";
        break;
    }
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(mc, lctx, chunks, 0, 0, params.n_batch, true, &n_past) != 0) {
        fprintf(stderr, "eval failed\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream gen(std::string(dir) + "/gen.txt");
    common_batch batch(lctx);
    for (int k = 0; k <= ngen; ++k) {
        const float * lg = llama_get_logits_ith(lctx, -1);
        if (k == 0) {
            std::ofstream(std::string(dir) + "/logits.f32", std::ios::binary).write((const char *) lg, n_vocab * sizeof(float));
        }
        int b1 = 0, b2 = -1;
        for (int i = 1; i < n_vocab; ++i) {
            if (lg[i] > lg[b1]) { b2 = b1; b1 = i; } else if (b2 < 0 || lg[i] > lg[b2]) { b2 = i; }
        }
        if (k == ngen) break;
        gen << b1 << "\t" << (lg[b1] - lg[b2]) << "\t" << common_token_to_piece(lctx, b1) << "\n";
        if (llama_vocab_is_eog(vocab, b1)) break;
        // (n_past is the helper's: past the picture's M-RoPE advance, not its length; the text goes on from there)
        batch.clear();
        batch.add(b1, n_past++, 0, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) break;
    }
    return 0;
}
