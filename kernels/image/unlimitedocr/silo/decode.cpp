// decode.cpp: the Unlimited-OCR / Unlimited-SVG silo's writing step (silo.h) - the router and the experts of one token
// on the GPU (no read-back, no wait a layer), and flash-decoding attention over a long cache (Unlimited-SVG keeps every
// written token: 30000 keys). Products a sub-group a row with vector loads; sums in float32.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <map>
#include <memory>
#include <mutex>

namespace {
using half = sycl::half;
constexpr int SG = 16;                 // lanes a sub-group
constexpr int WG = 256;                // work-items a group (16 sub-groups)
constexpr int CH = 256;                // keys a chunk of the decode attention
constexpr int HD = 128;                // the head
constexpr int64_t MAXN = 65536, MAXH = 64, MAXCHUNKS = MAXN / CH;
constexpr int64_t MAXE = 256, MAXK = 16, MAXF = 8192, MAXC = 4096;

struct State {
    float* part = nullptr;             // the attention's chunks: [head][chunk][2 + HD] (max, sum, weighted values)
    float* act = nullptr;              // the experts' activations [slot][F]
};
std::mutex mu;
std::map<ns_gpu*, std::unique_ptr<State>> states;

State& state(ns_gpu* g) {
    auto& s = states[g];
    if (!s) {
        s = std::make_unique<State>();
        s->part = sycl::malloc_device<float>((size_t) (MAXH * MAXCHUNKS * (2 + HD)), g->q);
        s->act = sycl::malloc_device<float>((size_t) (MAXK * MAXF), g->q);
        if (!s->part || !s->act) throw std::runtime_error("unlimitedocr silo: no memory for its scratch");
    }
    return *s;
}
}  // namespace

template <typename T>
int decode_attn_t(ns_gpu* g, const float* q, const T* k, const T* v, int64_t N, int64_t H, int64_t D, float* out) {
    if (D != HD || N < 1 || N > MAXN || H < 1 || H > MAXH) return ns_fail("ns_image_unlimitedocr_silo_decode_attn: heads of 128, up to 64 heads, 65536 keys");
    std::lock_guard<std::mutex> lock(mu);
    float* part = state(g).part;
    const int64_t nc = (N + CH - 1) / CH, C = H * D;
    const float scale = 1.0f / sycl::sqrt((float) D);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ql(sycl::range<1>(HD), h);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(CH), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(4 * HD), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (H * nc * WG)), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int64_t gi = it.get_group(0), c = gi % nc, hh = gi / nc;
            const int t = (int) it.get_local_id(0);
            if (t < HD) ql[t] = q[hh * HD + t];
            sycl::group_barrier(it.get_group());
            // the chunk's scores: a work-item a key, its 128 values read as 16 vectors of 8 (the query from local memory, the
            // same address for every work-item); no reduction a key
            const int64_t jt = c * CH + t;
            float s = -INFINITY;
            if (jt < N) {
                const T* kr = k + jt * C + hh * HD;
                float d = 0.0f;
                for (int i = 0; i < HD; i += 8) {
                    const sycl::vec<T, 8> a = *reinterpret_cast<const sycl::vec<T, 8>*>(kr + i);
                    for (int u = 0; u < 8; ++u) d += (float) a[u] * ql[i + u];
                }
                s = d * scale;
            }
            const float m = sycl::reduce_over_group(it.get_group(), s, sycl::maximum<float>());
            const float p = jt < N ? sycl::exp(s - m) : 0.0f;
            sl[t] = p;
            const float l = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
            sycl::group_barrier(it.get_group());
            // the weighted values: a work-item two features of every fourth key (a key's row read whole by 64 work-items)
            const int dp = t % (HD / 2), kq = t / (HD / 2);
            const int64_t lim = sycl::min((int64_t) CH, N - c * CH);
            float a0 = 0.0f, a1 = 0.0f;
            for (int64_t jl = kq; jl < lim; jl += WG / (HD / 2)) {
                const sycl::vec<T, 2> vv = *reinterpret_cast<const sycl::vec<T, 2>*>(v + (c * CH + jl) * C + hh * HD + 2 * dp);
                a0 += sl[jl] * (float) vv[0];
                a1 += sl[jl] * (float) vv[1];
            }
            red[kq * HD + 2 * dp] = a0;
            red[kq * HD + 2 * dp + 1] = a1;
            sycl::group_barrier(it.get_group());
            float* pp = part + (hh * nc + c) * (2 + HD);
            if (t < HD) pp[2 + t] = red[t] + red[HD + t] + red[2 * HD + t] + red[3 * HD + t];
            if (t == 0) {
                pp[0] = m;
                pp[1] = l;
            }
        });
    });
    // each head's chunks combined with the usual max-rescaling
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (H * HD)), sycl::range<1>(HD)), [=](sycl::nd_item<1> it) {
        const int64_t hh = it.get_group(0);
        const int d = (int) it.get_local_id(0);
        const float* base = part + hh * nc * (2 + HD);
        float M = -INFINITY;
        for (int64_t c = 0; c < nc; ++c) M = sycl::fmax(M, base[c * (2 + HD)]);
        float L = 0.0f, acc = 0.0f;
        for (int64_t c = 0; c < nc; ++c) {
            const float f = sycl::exp(base[c * (2 + HD)] - M);
            L += base[c * (2 + HD) + 1] * f;
            acc += base[c * (2 + HD) + 2 + d] * f;
        }
        out[hh * HD + d] = acc / L;
    });
    return 0;
}


extern "C" {

int ns_image_unlimitedocr_silo_decode_supported(ns_gpu*, int64_t C, int64_t E, int64_t K, int64_t F, int64_t D) {
    return C > 0 && C <= MAXC && C % 128 == 0 && E >= 1 && E <= MAXE && K >= 1 && K <= MAXK && F > 0 && F <= MAXF && F % 64 == 0 && D == HD ? 1 : 0;
}

int ns_image_unlimitedocr_silo_route(ns_gpu* g, const float* scores, int64_t E, int64_t K, int32_t* ids, float* w) {
    NS_TRY
    if (E < 1 || E > MAXE || K < 1 || K > E || K > MAXK) return ns_fail("ns_image_unlimitedocr_silo_route: up to 256 experts, 16 used");
    // one work-item: 64 scores (the host's routing, on the GPU)
    g->q.single_task([=]() {
        float mx = -INFINITY;
        for (int64_t i = 0; i < E; ++i) mx = sycl::fmax(mx, scores[i]);
        float sum = 0.0f;
        for (int64_t i = 0; i < E; ++i) sum += sycl::exp(scores[i] - mx);
        uint64_t taken[MAXE / 64] = {0, 0, 0, 0};
        for (int64_t k = 0; k < K; ++k) {
            int64_t best = -1;
            float bv = -INFINITY;
            for (int64_t i = 0; i < E; ++i) {
                if ((taken[i / 64] >> (i % 64)) & 1) continue;
                if (best < 0 || scores[i] > bv) { best = i; bv = scores[i]; }
            }
            taken[best / 64] |= 1ull << (best % 64);
            ids[k] = (int32_t) best;
            w[k] = sycl::exp(bv - mx) / sum;
        }
    });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_moe_gate_up(ns_gpu* g, const void* x, const void* w, int64_t C, int64_t F, const int32_t* ids, int64_t n, float* out) {
    NS_TRY
    if (C % 128 || C > MAXC || F % 64 || F > MAXF || n < 1 || n > MAXK) return ns_fail("ns_image_unlimitedocr_silo_moe_gate_up: C a multiple of 128, F of 64");
    const half* xh = static_cast<const half*>(x);
    const half* wh = static_cast<const half*>(w);
    const int64_t rows = n * 2 * F, per = WG / SG;
    const int64_t groups = (rows + per - 1) / per;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (groups * WG)), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t row = it.get_group(0) * per + sg.get_group_linear_id();
        if (row >= rows) return;
        const int lane = (int) sg.get_local_linear_id();
        const int64_t s = row / (2 * F), r = row % (2 * F);
        const int64_t e = ids ? ids[s] : s;
        const half* wr = wh + (e * 2 * F + r) * C;
        float acc = 0.0f;
        for (int64_t c = lane * 8; c < C; c += SG * 8) {
            const sycl::vec<half, 8> a = *reinterpret_cast<const sycl::vec<half, 8>*>(wr + c);
            const sycl::vec<half, 8> b = *reinterpret_cast<const sycl::vec<half, 8>*>(xh + c);
            for (int i = 0; i < 8; ++i) acc += (float) a[i] * (float) b[i];
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[s * 2 * F + r] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_moe_down(ns_gpu* g, const float* gu, const void* down, int64_t C, int64_t F, const int32_t* ids, const float* ws, int64_t n, float* x) {
    NS_TRY
    if (C % 128 || C > MAXC || F % 64 || F > MAXF || n < 1 || n > MAXK) return ns_fail("ns_image_unlimitedocr_silo_moe_down: C a multiple of 128, F of 64");
    std::lock_guard<std::mutex> lock(mu);
    float* act = state(g).act;
    // the activations: silu(gate) * up, a slot's F values
    g->q.parallel_for(sycl::range<1>((size_t) (n * F)), [=](sycl::id<1> id) {
        const int64_t s = id[0] / F, f = id[0] % F;
        const float a = gu[s * 2 * F + f], b = gu[s * 2 * F + F + f];
        act[id[0]] = a / (1.0f + sycl::exp(-a)) * b;
    });
    const half* dh = static_cast<const half*>(down);
    const int64_t per = WG / SG, groups = (C + per - 1) / per;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (groups * WG)), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r = it.get_group(0) * per + sg.get_group_linear_id();
        if (r >= C) return;
        const int lane = (int) sg.get_local_linear_id();
        float total = 0.0f;
        for (int64_t s = 0; s < n; ++s) {
            const int64_t e = ids ? ids[s] : s;
            const half* wr = dh + (e * C + r) * F;
            const float* ar = act + s * F;
            float acc = 0.0f;
            for (int64_t f = lane * 4; f < F; f += SG * 4) {
                const sycl::vec<half, 4> a = *reinterpret_cast<const sycl::vec<half, 4>*>(wr + f);
                const sycl::vec<float, 4> b = *reinterpret_cast<const sycl::vec<float, 4>*>(ar + f);
                for (int i = 0; i < 4; ++i) acc += (float) a[i] * b[i];
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            total += (ws ? ws[s] : 1.0f) * acc;
        }
        if (lane == 0) x[r] += total;
    });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_decode_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t N, int64_t H, int64_t D, float* out) {
    NS_TRY
    return decode_attn_t<float>(g, q, k, v, N, H, D, out);
    NS_CATCH
}

int ns_image_unlimitedocr_silo_decode_attn_half(ns_gpu* g, const float* q, const void* k, const void* v, int64_t N, int64_t H, int64_t D, float* out) {
    NS_TRY
    return decode_attn_t<half>(g, q, static_cast<const half*>(k), static_cast<const half*>(v), N, H, D, out);
    NS_CATCH
}

int ns_image_unlimitedocr_silo_kv_store(ns_gpu* g, const float* src, int64_t ss, void* dst, int64_t ds, int64_t rows, int64_t cols) {
    NS_TRY
    if (rows < 0 || cols < 0 || ss < cols || ds < cols) return ns_fail("ns_image_unlimitedocr_silo_kv_store: strides at least the row");
    half* o = static_cast<half*>(dst);
    if (rows * cols > 0)
        g->q.parallel_for(sycl::range<1>((size_t) (rows * cols)), [=](sycl::id<1> id) {
            const int64_t r = id[0] / cols, c = id[0] % cols;
            o[r * ds + c] = (half) src[r * ss + c];
        });
    return 0;
    NS_CATCH
}

// ---- Q8_0 copies for the writing step (the `weights q8` option): a matrix's values int8 [rows][K] and a half scale a
// block of 32 [rows][K / 32] (Q8_0's numbers, its blocks taken apart so a row reads as aligned vectors)

int ns_image_unlimitedocr_silo_q8_supported(ns_gpu*, int64_t K) {
    return K > 0 && K % 128 == 0 ? 1 : 0;
}

int ns_image_unlimitedocr_silo_quant_q8(ns_gpu* g, const void* src, int64_t rows, int64_t K, int8_t* qs, void* d) {
    NS_TRY
    if (K % 128 || rows < 0) return ns_fail("ns_image_unlimitedocr_silo_quant_q8: rows of a multiple of 128");
    const half* s = static_cast<const half*>(src);
    half* dh = static_cast<half*>(d);
    const int64_t blocks = rows * (K / 32);
    if (blocks > 0)
        g->q.parallel_for(sycl::range<1>((size_t) blocks), [=](sycl::id<1> id) {
            const int64_t b = id[0];
            const half* x = s + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = sycl::fmax(amax, sycl::fabs((float) x[i]));
            const float sc = amax / 127.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            for (int i = 0; i < 32; ++i) qs[b * 32 + i] = (int8_t) sycl::rint((float) x[i] * inv);
            dh[b] = (half) sc;
        });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_gemv_q8(ns_gpu* g, const void* x, const int8_t* qs, const void* d, int64_t R, int64_t K, const int32_t* ids, int64_t n, float* out) {
    NS_TRY
    if (K % 128 || R < 1 || n < 1 || n > MAXK) return ns_fail("ns_image_unlimitedocr_silo_gemv_q8: rows of a multiple of 128");
    const half* xh = static_cast<const half*>(x);
    const half* dh = static_cast<const half*>(d);
    const int64_t rows = n * R, per = WG / SG, groups = (rows + per - 1) / per;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (groups * WG)), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t row = it.get_group(0) * per + sg.get_group_linear_id();
        if (row >= rows) return;
        const int lane = (int) sg.get_local_linear_id();
        const int64_t s = row / R, r = row % R;
        const int64_t e = ids ? ids[s] : s;
        const int64_t wr = e * R + r;
        const int8_t* q = qs + wr * K;
        const half* dr = dh + wr * (K / 32);
        float acc = 0.0f;
        for (int64_t c = lane * 8; c < K; c += SG * 8) {
            const sycl::vec<int8_t, 8> a = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(q + c);
            const sycl::vec<half, 8> b = *reinterpret_cast<const sycl::vec<half, 8>*>(xh + c);
            float p = 0.0f;
            for (int i = 0; i < 8; ++i) p += (float) a[i] * (float) b[i];
            acc += p * (float) dr[c / 32];
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[s * R + r] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_moe_down_q8(ns_gpu* g, const float* gu, const int8_t* qs, const void* d, int64_t C, int64_t F, const int32_t* ids, const float* ws, int64_t n,
                                           float* x) {
    NS_TRY
    if (C % 128 || C > MAXC || F % 128 || F > MAXF || n < 1 || n > MAXK) return ns_fail("ns_image_unlimitedocr_silo_moe_down_q8: C and F multiples of 128");
    std::lock_guard<std::mutex> lock(mu);
    float* act = state(g).act;
    g->q.parallel_for(sycl::range<1>((size_t) (n * F)), [=](sycl::id<1> id) {
        const int64_t s = id[0] / F, f = id[0] % F;
        const float a = gu[s * 2 * F + f], b = gu[s * 2 * F + F + f];
        act[id[0]] = a / (1.0f + sycl::exp(-a)) * b;
    });
    const half* dh = static_cast<const half*>(d);
    const int64_t per = WG / SG, groups = (C + per - 1) / per;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (groups * WG)), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r = it.get_group(0) * per + sg.get_group_linear_id();
        if (r >= C) return;
        const int lane = (int) sg.get_local_linear_id();
        float total = 0.0f;
        for (int64_t s = 0; s < n; ++s) {
            const int64_t e = ids ? ids[s] : s;
            const int8_t* q = qs + (e * C + r) * F;
            const half* dr = dh + (e * C + r) * (F / 32);
            const float* ar = act + s * F;
            float acc = 0.0f;
            for (int64_t f = lane * 8; f < F; f += SG * 8) {
                const sycl::vec<int8_t, 8> a = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(q + f);
                const sycl::vec<float, 4> b0 = *reinterpret_cast<const sycl::vec<float, 4>*>(ar + f);
                const sycl::vec<float, 4> b1 = *reinterpret_cast<const sycl::vec<float, 4>*>(ar + f + 4);
                float p = 0.0f;
                for (int i = 0; i < 4; ++i) p += (float) a[i] * b0[i] + (float) a[4 + i] * b1[i];
                acc += p * (float) dr[f / 32];
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            total += (ws ? ws[s] : 1.0f) * acc;
        }
        if (lane == 0) x[r] += total;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
