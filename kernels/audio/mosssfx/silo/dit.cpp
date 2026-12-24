// dit.cpp (the mosssfx silo): the DiT step's kernels, fused where the shared ones take a pass each (msfxs.h). The
// products with their epilogues are the trellis2 silo's mm.cpp copied and changed (rule 6): GELU-tanh before the
// rounding to half, and the gated residual add into the float32 stream as binary_mul + sum post-ops, so the 8,960-wide
// middle and the 1,536-wide product outputs are never written and read back in half. The layer norm is its norm.cpp's
// sub-group-a-row form (the shared nsd_layer_norm gives a row one work-item looping over its 1,536 values twice). Wan's
// q / k RMS norms over all 1,536 features and the rotary positions are one pass over the fused q k v product's rows.
// The step can be recorded once as a command graph and replayed (ming3's silo's graph calls, copied).
#include "ns.h"
#include "ns_internal.hpp"
#include "msfxs.h"

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace {
using dnnl::memory;
using half = sycl::half;
namespace X = sycl::ext::oneapi::experimental;

struct Mm {
    dnnl::engine eng;
    dnnl::stream st;
    std::map<std::tuple<int64_t, int64_t, int64_t, int, int, int, int>, dnnl::matmul> prims;
};

std::mutex mu;
std::map<ns_gpu*, std::unique_ptr<Mm>> ctxs;

Mm& mm(ns_gpu* g) {
    auto& d = ctxs[g];
    if (!d) {
        d = std::make_unique<Mm>();
        d->eng = dnnl::sycl_interop::make_engine(g->dev, g->ctx);
        d->st = dnnl::sycl_interop::make_stream(d->eng, g->q);
    }
    return *d;
}

memory usm(const memory::desc& md, const dnnl::engine& eng, const void* p) {
    return dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(p));
}

constexpr int SG = 32, ROWS = 8;   // the norms: a sub-group a row, 8 rows a work-group

// float32 rows of C (C = 32 PER) -> LN(x) * weight + bias in half
template <int PER>
void ln_rows(sycl::queue& q, const float* x, int64_t M, float eps, const float* weight, const float* bias, half* out) {
    constexpr int64_t C = (int64_t) PER * SG;
    const size_t groups = (size_t) ((M + ROWS - 1) / ROWS);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * ROWS * SG), sycl::range<1>(ROWS * SG)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r = (int64_t) it.get_group(0) * ROWS + sg.get_group_linear_id();
        if (r >= M) return;
        const int l = (int) sg.get_local_linear_id();
        float v[PER];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            v[i] = x[r * C + l + i * SG];
            s += v[i];
        }
        const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) C;
        float qq = 0.f;
#pragma unroll
        for (int i = 0; i < PER; ++i) qq += (v[i] - mean) * (v[i] - mean);
        const float rs = sycl::rsqrt(sycl::reduce_over_group(sg, qq, sycl::plus<float>()) / (float) C + eps);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int64_t c = l + i * SG;
            out[r * C + c] = (half) ((v[i] - mean) * rs * weight[c] + bias[c]);
        }
    });
}

// rows of half, `parts` slices of C at x + p C (row stride ld): each RMS normed over its C (times its weight), then,
// with cs, its heads of 128 rotated - pairs (j, 64 + j) by the row's position (row % T) - in float32 before the one
// rounding to half. Lane l holds columns l + 32 i: a head is 4 of those slots, its pair partner 2 slots on.
template <int PER>
void rms_rope_rows(sycl::queue& q, half* x, int64_t M, int64_t ld, int parts, const float* w0, const float* w1, float eps, const float* cs, int64_t T) {
    constexpr int64_t C = (int64_t) PER * SG;
    constexpr int HS = 128 / SG, PAIR = HS / 2;   // slots a head, the partner's distance
    const size_t groups = (size_t) ((M * parts + ROWS - 1) / ROWS);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * ROWS * SG), sycl::range<1>(ROWS * SG)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t rp = (int64_t) it.get_group(0) * ROWS + sg.get_group_linear_id();
        if (rp >= M * parts) return;
        const int64_t r = rp / parts;
        const int p = (int) (rp % parts);
        half* row = x + r * ld + p * C;
        const float* w = p == 0 ? w0 : w1;
        const int l = (int) sg.get_local_linear_id();
        float v[PER];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            v[i] = (float) row[l + i * SG];
            s += v[i] * v[i];
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) C + eps);
#pragma unroll
        for (int i = 0; i < PER; ++i) v[i] = v[i] * inv * w[l + i * SG];
        if (cs) {
            const float* c0 = cs + (r % T) * 128;   // (cos, sin) for the 64 pairs
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                if (i % HS < PAIR) {
                    const int j = l + (i % HS) * SG;   // the pair, 0..63
                    const float co = c0[2 * j], si = c0[2 * j + 1];
                    const float a = v[i], b = v[i + PAIR];
                    v[i] = a * co - b * si;
                    v[i + PAIR] = b * co + a * si;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < PER; ++i) row[l + i * SG] = (half) v[i];
    });
}

using Graph = X::command_graph<X::graph_state::modifiable>;
using Exec = X::command_graph<X::graph_state::executable>;
}  // namespace

extern "C" {

int ns_msfxs_linear_supported(int epi, int out_dt) {
    switch (epi) {
        case NS_MSFXS_PLAIN: case NS_MSFXS_GELU: return out_dt == 0 || out_dt == 1;
        case NS_MSFXS_RESID: return out_dt == 0;
        default: return 0;
    }
}

int ns_msfxs_linear(ns_gpu* g, const void* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, void* out, int out_dt, int epi,
                    const float* gate) {
    NS_TRY
    if (!ns_msfxs_linear_supported(epi, out_dt)) return ns_fail("ns_msfxs_linear: an epilogue or output type it does not take");
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    std::lock_guard<std::mutex> l(mu);
    Mm& d = mm(g);
    const auto odt = out_dt == 0 ? memory::data_type::f32 : memory::data_type::f16;
    memory::desc smd({M, K}, memory::data_type::f16, memory::format_tag::ab);
    memory::desc wmd({K, N}, memory::data_type::f16, memory::format_tag::ba);   // the [N, K] buffer, read transposed
    memory::desc bmd({1, N}, memory::data_type::f32, memory::format_tag::ab);
    memory::desc dmd({M, N}, odt, memory::format_tag::ab);
    const int gated = epi == NS_MSFXS_RESID && gate ? 1 : 0;
    auto key = std::make_tuple(M, K, N, bias ? 1 : 0, out_dt, epi, gated);
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        dnnl::post_ops po;
        if (epi == NS_MSFXS_GELU) po.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.f, 0.f);
        if (epi == NS_MSFXS_RESID) {
            if (gated) po.append_binary(dnnl::algorithm::binary_mul, bmd);
            po.append_sum(1.f);
        }
        dnnl::primitive_attr attr;
        attr.set_post_ops(po);
        auto pd = bias ? dnnl::matmul::primitive_desc(d.eng, smd, wmd, bmd, dmd, attr) : dnnl::matmul::primitive_desc(d.eng, smd, wmd, dmd, attr);
        it = d.prims.emplace(key, dnnl::matmul(pd)).first;
    }
    std::unordered_map<int, memory> args{{DNNL_ARG_SRC, usm(smd, d.eng, x)}, {DNNL_ARG_WEIGHTS, usm(wmd, d.eng, w)}, {DNNL_ARG_DST, usm(dmd, d.eng, out)}};
    if (bias) args.insert({DNNL_ARG_BIAS, usm(bmd, d.eng, bias)});
    if (gated) args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, usm(bmd, d.eng, gate)});
    it->second.execute(d.st, args);
    return 0;
    } catch (const dnnl::error& e) { return ns_fail(std::string("ns_msfxs_linear: oneDNN: ") + e.what());
    NS_CATCH
}

int ns_msfxs_ln_supported(int64_t C) {
    return C == 1536;
}

int ns_msfxs_ln(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, const float* weight, const float* bias, void* out) {
    NS_TRY
    if (!ns_msfxs_ln_supported(C) || !weight || !bias) return ns_fail("ns_msfxs_ln: rows of 1536 with a weight and a bias");
    if (M <= 0) return 0;
    ln_rows<1536 / SG>(g->q, x, M, eps, weight, bias, (half*) out);
    return 0;
    NS_CATCH
}

int ns_msfxs_rms_rope_supported(int64_t C) {
    return C == 1536;
}

int ns_msfxs_rms_rope(ns_gpu* g, void* x, int64_t M, int64_t ld, int64_t C, int parts, const float* w0, const float* w1, float eps, const float* cs,
                      int64_t T) {
    NS_TRY
    if (!ns_msfxs_rms_rope_supported(C) || parts < 1 || parts > 2 || ld < parts * C || (cs && T <= 0) || !w0 || (parts == 2 && !w1))
        return ns_fail("ns_msfxs_rms_rope: 1 or 2 slices of 1536 a row, their weights, a row stride that holds them");
    if (M <= 0) return 0;
    rms_rope_rows<1536 / SG>(g->q, (half*) x, M, ld, parts, w0, w1, eps, cs, T);
    return 0;
    NS_CATCH
}

int ns_msfxs_graph_begin(ns_gpu* g, void** graph) {
    NS_TRY
    auto* gr = new Graph(g->q.get_context(), g->q.get_device());
    try {
        gr->begin_recording(g->q);
    } catch (...) {
        delete gr;
        throw;
    }
    *graph = gr;
    return 0;
    NS_CATCH
}

int ns_msfxs_graph_end(ns_gpu* g, void* graph, void** exec) {
    NS_TRY
    auto* gr = (Graph*) graph;
    if (exec) *exec = nullptr;
    try {
        gr->end_recording(g->q);
        if (exec) *exec = new Exec(gr->finalize());
    } catch (...) {
        delete gr;
        throw;
    }
    delete gr;
    return 0;
    NS_CATCH
}

int ns_msfxs_graph_launch(ns_gpu* g, void* exec) {
    NS_TRY
    g->q.ext_oneapi_graph(*(Exec*) exec);
    return 0;
    NS_CATCH
}

void ns_msfxs_graph_free(void* exec) {
    delete (Exec*) exec;
}

}  // extern "C"
