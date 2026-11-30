// lm.cpp: the llama engine's silo (silo.h) - decode rows of a llama-architecture model (DeepSeek-LLM 7B, Janus-Pro's
// language model) from its Q4_K / Q6_K blocks, and a prompt pass's weights expanded straight to half. A copy of the
// Janus-Pro picture engine's silo (kernels/image/janus/silo/lm.cpp: the same model, an image engine, so its own copy -
// CONTRIBUTING.md rule 4), plus dequant_f16. The products are the qwen35 silo's dp4a scheme (kernels/llm/qwen35/silo/
// mmvq.cpp), the norm + quantize its ns_q35_rms_q8, the attention a flash-decode of its own.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "ns_q8_1.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace llama_silo {
constexpr int QK = 256, WARPS = 4, WARP = 32;

// ---- NS_PROFILE=gpu: each op's events, timed when reported
struct Prof {
    std::mutex mu;
    std::vector<std::pair<const char*, sycl::event>> ev;
};
Prof& prof() {
    static Prof p;
    return p;
}
inline void note(ns_gpu* g, const char* op, const sycl::event& e) {
    static const bool on = [] {
        const char* p = std::getenv("NS_PROFILE");
        return p && std::string(p) == "gpu";
    }();
    if (!on || !g->q.has_property<sycl::property::queue::enable_profiling>()) return;
    std::lock_guard<std::mutex> lk(prof().mu);
    if (prof().ev.size() < (1u << 20)) prof().ev.emplace_back(op, e);
}

inline int dp4a(int a, int b, int c) {   // four signed bytes' products added to c (the compiler emits dp4a)
    return c + ((a << 24) >> 24) * ((b << 24) >> 24) + ((a << 16) >> 24) * ((b << 16) >> 24) + ((a << 8) >> 24) * ((b << 8) >> 24) + (a >> 24) * (b >> 24);
}
inline int dp4a4(const sycl::int4 a, const sycl::int4 b, int acc) {
    acc = dp4a(a.x(), b.x(), acc); acc = dp4a(a.y(), b.y(), acc); acc = dp4a(a.z(), b.z(), acc); return dp4a(a.w(), b.w(), acc);
}

// the split layout's size: quants, scales and 16-sums of ncols columns, 256-aligned
inline size_t split_bytes(int64_t n_in, int64_t ncols) { return (size_t) ((ncols * n_in + ncols * (n_in / 32) * 2 + ncols * (n_in / 16) * 2 + 255) / 256 * 256); }

// one column of the split layout: block b's quants at qs + 32 b, its scale d[b], its two 16-sums sm[2b], sm[2b + 1]
struct XA {
    const int8_t* qs;
    const sycl::half* d;
    const int16_t* sm;
    sycl::int4 q16(int b, int h) const { return *reinterpret_cast<const sycl::int4*>(qs + 32 * b + 16 * h); }
    float dd(int b) const { return (float) d[b]; }
    int sum16(int b, int h) const { return sm[2 * b + h]; }
};
inline XA xcol(const int8_t* xs, int n_in, int ncols, int j) {
    const sycl::half* d = reinterpret_cast<const sycl::half*>(xs + std::size_t(ncols) * n_in);
    const int16_t* sm = reinterpret_cast<const int16_t*>(d + std::size_t(ncols) * (n_in / 32));
    return XA{xs + std::size_t(j) * n_in, d + std::size_t(j) * (n_in / 32), sm + std::size_t(j) * (n_in / 16)};
}

// The weights as the silo keeps them: the file's blocks regrouped at load (silo.h: "repacked"), every load aligned and
// the scales already unpacked - the B65's products were ALU-bound on the file's layout (Q4_K 213, Q6_K 141 GB/s at two
// rows: Q6_K's 210-byte blocks are only 2-byte aligned, and Q4_K's 6-bit scales took ~30 operations a lane).
//
// ---- Q4_K: qs [nb][128], then [nb][5] words: d | dmin (half2), then for each pair p of 32-value sub-blocks the bytes
// scale(2p), scale(2p + 1), min(2p), min(2p + 1). Lane g = pair g >> 1, half g & 1: 16 bytes of qs, 32 quants of two
// sub-blocks (the qwen35 silo's WideQ4K plan)
struct WQ4K {
    struct W { sycl::int4 lo, hi; float dl, dh, ml, mh; };
    static W load(const uint8_t* w, std::size_t nb, std::size_t blk, int g) {
        W r;
        const sycl::int4 q = reinterpret_cast<const sycl::int4*>(w + blk * 128)[g];
        r.lo = sycl::int4(q.x() & 0x0f0f0f0f, q.y() & 0x0f0f0f0f, q.z() & 0x0f0f0f0f, q.w() & 0x0f0f0f0f);
        r.hi = sycl::int4((q.x() >> 4) & 0x0f0f0f0f, (q.y() >> 4) & 0x0f0f0f0f, (q.z() >> 4) & 0x0f0f0f0f, (q.w() >> 4) & 0x0f0f0f0f);
        const uint32_t* meta = reinterpret_cast<const uint32_t*>(w + nb * 128) + blk * 5;
        const uint32_t dmw = meta[0], sm = meta[1 + (g >> 1)];
        const float d = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw & 0xffff)), dmin = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw >> 16));
        r.dl = d * (float) (sm & 0xff);
        r.dh = d * (float) ((sm >> 8) & 0xff);
        r.ml = dmin * (float) ((sm >> 16) & 0xff);
        r.mh = dmin * (float) (sm >> 24);
        return r;
    }
    struct X { sycl::int4 ua, uc; float da, dc; int sa, sc; };
    static X xload(int g, const XA& xa, int b0) {
        X v; const int sb = 2 * (g >> 1), half = g & 1;
        const int a = b0 + sb, c = b0 + sb + 1;
        v.ua = xa.q16(a, half); v.uc = xa.q16(c, half);
        v.da = xa.dd(a); v.dc = xa.dd(c);
        v.sa = xa.sum16(a, half); v.sc = xa.sum16(c, half);
        return v;
    }
    static float dot(const W& r, const X& v) {
        return v.da * (r.dl * (float) dp4a4(r.lo, v.ua, 0) - r.ml * (float) v.sa) +
               v.dc * (r.dh * (float) dp4a4(r.hi, v.uc, 0) - r.mh * (float) v.sc);
    }
};

// ---- Q6_K: ql [nb][128], qh [nb][64], scales [nb][16] int8, d [nb] half (the file's block fields, each its own array). Lane
// g takes values [32g, 32g + 32): half n = g >> 2, group j = g & 3 (ggml's q1..q4: values l, l + 32, l + 64, l + 96 of the
// half) - low nibbles of ql[64n + 32 (j & 1) + l] for j < 2, high ones for j >= 2, bits 2j of qh[32n + l], scales 8n + 2j
// (l < 16) and + 1. A quant is (6 bits) - 32: the 32 x the activations' 16-sums taken off each 16
struct WQ6K {
    struct W { sycl::int4 lo, hi; float s0, s1; };
    static W load(const uint8_t* w, std::size_t nb, std::size_t blk, int g) {
        W r;
        const int n = g >> 2, j = g & 3;
        const sycl::int4* ql = reinterpret_cast<const sycl::int4*>(w + blk * 128 + 64 * n + 32 * (j & 1));
        const sycl::int4* qh = reinterpret_cast<const sycl::int4*>(w + nb * 128 + blk * 64 + 32 * n);
        const sycl::int4 l0 = ql[0], l1 = ql[1], h0 = qh[0], h1 = qh[1];
        const int ls = 4 * (j >> 1), hs = 2 * j;
        auto q6 = [&](int lv, int hv) { return ((lv >> ls) & 0x0f0f0f0f) | (((hv >> hs) & 0x03030303) << 4); };
        r.lo = sycl::int4(q6(l0.x(), h0.x()), q6(l0.y(), h0.y()), q6(l0.z(), h0.z()), q6(l0.w(), h0.w()));
        r.hi = sycl::int4(q6(l1.x(), h1.x()), q6(l1.y(), h1.y()), q6(l1.z(), h1.z()), q6(l1.w(), h1.w()));
        const uint16_t sc = reinterpret_cast<const uint16_t*>(w + nb * 192 + blk * 16)[4 * n + j];   // scales 8n + 2j, + 1
        const float d = (float) reinterpret_cast<const sycl::half*>(w + nb * 208)[blk];
        r.s0 = d * (float) (int8_t) (sc & 0xff);
        r.s1 = d * (float) (int8_t) (sc >> 8);
        return r;
    }
    struct X { sycl::int4 u0, u1; float d; int m0, m1; };
    static X xload(int g, const XA& xa, int b0) { return X{xa.q16(b0 + g, 0), xa.q16(b0 + g, 1), xa.dd(b0 + g), xa.sum16(b0 + g, 0), xa.sum16(b0 + g, 1)}; }
    static float dot(const W& r, const X& v) {
        return v.d * (r.s0 * (float) (dp4a4(r.lo, v.u0, 0) - 32 * v.m0) + r.s1 * (float) (dp4a4(r.hi, v.u1, 0) - 32 * v.m1));
    }
};

// a sub-group R rows: lanes (g = lane & 7, sub = lane >> 3) - lane g's 32 values of every fourth 256-block from sub, the
// activations loaded once for the R rows
template <typename F, int NCOLS, int R>
void wide_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ x, float* __restrict__ y, int n_in, int n_out, bool acc, const sycl::nd_item<3>& item) {
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int blocks_per_row = n_in / QK;
    const int g = lane & 7, sub = lane >> 3;
    auto sg = item.get_sub_group();
    XA xa[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) xa[j] = xcol(x, n_in, NCOLS, j);
    const std::size_t nb = std::size_t(n_out) * blocks_per_row;
    for (int row0 = (int(item.get_group(2)) * WARPS + warp) * R; row0 < n_out; row0 += int(item.get_group_range(2)) * WARPS * R) {
        float a[R][NCOLS] = {};
        for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
            typename F::W wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = F::load(w, nb, std::size_t(sycl::min(row0 + r, n_out - 1)) * blocks_per_row + kbx, g);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const typename F::X xv = F::xload(g, xa[j], kbx * (QK / 32));
#pragma unroll
                for (int r = 0; r < R; ++r) a[r][j] += F::dot(wv[r], xv);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float v = a[r][j];
#pragma unroll
                for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
                if (lane == 0 && row0 + r < n_out) {
                    float* yp = y + std::size_t(j) * n_out + row0 + r;
                    *yp = acc ? *yp + v : v;
                }
            }
    }
}
template <typename F, int NCOLS, int R>
sycl::event launch(sycl::queue& q, const void* weights, const void* xs, float* y, int n_in, int n_out, bool acc) {
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const int8_t*>(xs);
    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * R - 1) / (WARPS * R));
    return q.parallel_for(sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
                          [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] { wide_kernel<F, NCOLS, R>(w, x, y, n_in, n_out, acc, it); });
}
template <typename F, int R>
sycl::event wide_r(sycl::queue& q, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, bool acc) {
    switch (ncols) {
        case 1: return launch<F, 1, R>(q, w, x, y, n_in, n_out, acc);
        case 2: return launch<F, 2, R>(q, w, x, y, n_in, n_out, acc);
        case 3: return launch<F, 3, R>(q, w, x, y, n_in, n_out, acc);
        case 4: return launch<F, 4, R>(q, w, x, y, n_in, n_out, acc);
        case 5: return launch<F, 5, R>(q, w, x, y, n_in, n_out, acc);
        case 6: return launch<F, 6, R>(q, w, x, y, n_in, n_out, acc);
        case 7: return launch<F, 7, R>(q, w, x, y, n_in, n_out, acc);
        default: return launch<F, 8, R>(q, w, x, y, n_in, n_out, acc);
    }
}
// rows a sub-group: each lane's activations then serve 2 or 4 rows (B65, two columns, ms of the 575 steps' products: one row
// Q4_K 2466 / Q4_K wide 6831 / Q6_K 2174; two rows 1560 / 4151 / 1531; four 1473 / 4152 / 1634)
template <typename F>
sycl::event wide(sycl::queue& q, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, bool acc, int rows) {
    if (rows >= 4) return wide_r<F, 4>(q, w, x, y, n_in, n_out, ncols, acc);
    return wide_r<F, 2>(q, w, x, y, n_in, n_out, ncols, acc);
}

// the Q8_1 block of 32 values a sub-group holds (lane l value v): written to the split layout at value index i
inline void q8_store(const sycl::sub_group& sg, float v, int8_t* qs, sycl::half* d, int16_t* sm, int64_t i) {
    float amax = sycl::fabs(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
    const float dd = ns::q8_1_finite(amax / 127.0f);
    const int8_t qv = ns::q8_1_quant(v, dd, amax);
    int t = qv;   // the 16-value group's sum (lanes 0-15, 16-31)
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) t += sycl::permute_group_by_xor(sg, t, o);
    const int l = int(i % 32);
    qs[i] = qv;
    if (l == 0) d[i / 32] = (sycl::half) dd;
    if (l % 16 == 0) sm[i / 16] = (int16_t) t;
}

// the slots as a kernel takes them (by value)
struct Slots {
    sycl::half* k[8];
    sycl::half* v[8];
    int32_t p0[8], n[8], r0[8];
    int32_t count;
    // row r's slot and position
    inline void at(int r, int& s, int& p) const {
        s = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i)
            if (i < count && r >= r0[i]) s = i;
        p = p0[s] + (r - r0[s]);
    }
};
inline Slots slots_of(const ns_llm_llama_slots* s) {
    Slots o{};
    for (int i = 0; i < 8; ++i) {
        o.k[i] = static_cast<sycl::half*>(s->k[i]);
        o.v[i] = static_cast<sycl::half*>(s->v[i]);
        o.p0[i] = s->p0[i];
        o.n[i] = s->n[i];
        o.r0[i] = s->r0[i];
    }
    o.count = s->count;
    return o;
}

constexpr int CH = 32;   // the attention's keys a sub-group (B65, 575 steps: 64 keys 754 ms, 32 502, 16 539, 128 893)
}  // namespace llama_silo

using namespace llama_silo;

extern "C" {

int ns_llm_llama_silo_supported(int type, int64_t n_in) { return (type == 12 || type == 14) && n_in > 0 && n_in % QK == 0; }

size_t ns_llm_llama_silo_q8_bytes(int64_t n_in, int64_t ncols) { return split_bytes(n_in, ncols); }

int ns_llm_llama_silo_quantize(ns_gpu* g, const float* x, void* xs, int64_t n_in, int64_t ncols) {
    NS_TRY
    if (n_in % 32 != 0) return ns_fail("ns_llm_llama_silo_quantize: a width of whole 32-blocks");
    const int64_t n = ncols * n_in;
    int8_t* qs = static_cast<int8_t*>(xs);
    sycl::half* d = reinterpret_cast<sycl::half*>(qs + n);
    int16_t* sm = reinterpret_cast<int16_t*>(d + n / 32);
    auto e = g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + 255) / 256 * 256)), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t i = it.get_global_id(0);
        if (i - i % 32 >= n) return;   // whole sub-groups only (n is whole blocks)
        q8_store(it.get_sub_group(), x[i], qs, d, sm, i);
    });
    note(g, "quantize", e);
    return 0;
    NS_CATCH
}

int ns_llm_llama_silo_swiglu_q8(ns_gpu* g, const float* gate, const float* up, int64_t stride, void* xs, int64_t rows, int64_t nf) {
    NS_TRY
    if (nf % 32 != 0) return ns_fail("ns_llm_llama_silo_swiglu_q8: a width of whole 32-blocks");
    const int64_t n = rows * nf;
    int8_t* qs = static_cast<int8_t*>(xs);
    sycl::half* d = reinterpret_cast<sycl::half*>(qs + n);
    int16_t* sm = reinterpret_cast<int16_t*>(d + n / 32);
    auto e = g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + 255) / 256 * 256)), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t i = it.get_global_id(0);
        if (i - i % 32 >= n) return;
        const int64_t r = i / nf, c = i % nf;
        const float a = gate[r * stride + c], b = up[r * stride + c];
        q8_store(it.get_sub_group(), a / (1.0f + sycl::exp(-a)) * b, qs, d, sm, i);
    });
    note(g, "swiglu_q8", e);
    return 0;
    NS_CATCH
}

// qwen35's ns_q35_rms_q8: a work-group a (row, slice of 256 values) - each sums the whole row's squares (from the cache)
// and quantizes its slice's 8 blocks
int ns_llm_llama_silo_rms_q8(ns_gpu* g, const float* x, const float* w, void* xs, int64_t rows, int64_t C, float eps) {
    NS_TRY
    constexpr int WG = 256, NSG = WG / 32;
    if (C % WG != 0) return ns_fail("ns_llm_llama_silo_rms_q8: rows of a multiple of 256");
    int8_t* xq = static_cast<int8_t*>(xs);
    sycl::half* xd = reinterpret_cast<sycl::half*>(xq + rows * C);
    int16_t* xsm = reinterpret_cast<int16_t*>(xd + rows * C / 32);
    const int64_t slices = C / WG;
    auto e = g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(NSG), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (rows * slices) * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int64_t r = it.get_group(0) / slices, c = (it.get_group(0) % slices) * WG + tid;
            const float* xr = x + r * C;
            float s = 0.f;
            for (int64_t i = tid; i < C; i += WG) s += xr[i] * xr[i];
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (lane == 0) part[sgi] = s;
            sycl::group_barrier(it.get_group());
            float t = 0.f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) t += part[i];
            const float inv = 1.f / sycl::sqrt(t / (float) C + eps);
            q8_store(sg, xr[c] * inv * w[c], xq, xd, xsm, r * C + c);
        });
    });
    note(g, "rms_q8", e);
    return 0;
    NS_CATCH
}

int ns_llm_llama_silo_mmvq(ns_gpu* g, int type, const void* w, const void* xs, float* y, int64_t n_in, int64_t n_out, int64_t ncols, int acc) {
    NS_TRY
    if (ncols < 1 || ncols > 8) return ns_fail("ns_llm_llama_silo_mmvq: 1..8 columns");
    if (!ns_llm_llama_silo_supported(type, n_in)) return ns_fail("ns_llm_llama_silo_mmvq: ggml type " + std::to_string(type) + " at width " + std::to_string(n_in));
    const int ni = (int) n_in, no = (int) n_out, nc = (int) ncols;
    sycl::event e = type == 12 ? wide<WQ4K>(g->q, w, xs, y, ni, no, nc, acc != 0, no <= ni ? 4 : 2) : wide<WQ6K>(g->q, w, xs, y, ni, no, nc, acc != 0, 2);
    note(g, type == 12 ? (n_out > n_in ? "mmvq q4k up" : "mmvq q4k") : "mmvq q6k", e);
    return 0;
    NS_CATCH
}

int ns_llm_llama_silo_rope_kv(ns_gpu* g, float* q, int64_t qstride, const float* k, int64_t kstride, const float* v, int64_t vstride, int64_t T, int64_t hq,
                                int64_t hk, int64_t d, float theta, const ns_llm_llama_slots* sl) {
    NS_TRY
    if (T <= 0) return 0;
    if (d % 2 != 0 || d > 256 || sl->count < 1 || sl->count > 8) return ns_fail("ns_llm_llama_silo_rope_kv: the shape");
    const Slots s = slots_of(sl);
    const int64_t half = d / 2, nkv = hk * d;
    // a work-item a (row, pair) of the q heads, then of the k heads (each also storing that pair of v)
    const int64_t per = (hq + hk) * half;
    const float lt = std::log(theta);
    auto e = g->q.parallel_for(sycl::range<1>((size_t) (T * per)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int r = (int) (i / per);
        int64_t rem = i % per;
        int si, p;
        s.at(r, si, p);
        const bool isk = rem >= hq * half;
        if (isk) rem -= hq * half;
        const int64_t h = rem / half, j = rem % half;
        const float ang = (float) p * sycl::exp(-2.0f * (float) j / (float) d * lt);
        const float c = sycl::cos(ang), sn = sycl::sin(ang);
        const float* pr = isk ? k + r * kstride + h * d + 2 * j : q + r * qstride + h * d + 2 * j;
        const float a = pr[0], b = pr[1];
        const float x0 = a * c - b * sn, x1 = a * sn + b * c;
        if (!isk) {
            float* pq = q + r * qstride + h * d + 2 * j;
            pq[0] = x0;
            pq[1] = x1;
            return;
        }
        sycl::half* kc = s.k[si] + (int64_t) p * nkv + h * d + 2 * j;
        sycl::half* vc = s.v[si] + (int64_t) p * nkv + h * d + 2 * j;
        kc[0] = (sycl::half) x0;
        kc[1] = (sycl::half) x1;
        const float* pv = v + r * vstride + h * d + 2 * j;
        vc[0] = (sycl::half) pv[0];
        vc[1] = (sycl::half) pv[1];
    });
    note(g, "rope_kv", e);
    return 0;
    NS_CATCH
}

int64_t ns_llm_llama_silo_attn_scratch(int64_t T, int64_t hq, int64_t d, int64_t cap) { return T * hq * ((cap + CH - 1) / CH) * (d + 2); }

// partials: a sub-group a (row, head, chunk of CH keys), 4 chunks a work-group, 4 keys at a time - lane (key pl, eighth qd) holds 16 of the 128
// dimensions; a score summed over 8 lanes, an online softmax over the groups of 4; (max, sum, the weighted values) to
// scratch. Merge: a sub-group a (row, head).
int ns_llm_llama_silo_attn(ns_gpu* g, const float* q, int64_t qstride, int64_t T, int64_t hq, int64_t hk, int64_t d, int64_t cap,
                             const ns_llm_llama_slots* sl, float* out, float* scratch) {
    NS_TRY
    if (T <= 0) return 0;
    if (d != 128 || hk <= 0 || hq % hk != 0 || T > 8 || sl->count < 1 || sl->count > 8) return ns_fail("ns_llm_llama_silo_attn: the shape (heads of 128, at most 8 rows)");
    const Slots s = slots_of(sl);
    const int64_t nch = (cap + CH - 1) / CH, nkv = hk * d, rep = hq / hk;
    // the chunks launched: up to the rows' last position, 4 a work-group
    int64_t hi = 0;
    for (int i = 0; i < sl->count; ++i) hi = std::max<int64_t>(hi, (int64_t) sl->p0[i] + sl->n[i]);
    const int64_t ngr = (std::min(hi, cap) + 4 * CH - 1) / (4 * CH);
    const float scale = 1.0f / std::sqrt((float) d);
    auto e1 = g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * hq * ngr) * 128), sycl::range<1>(128)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        auto sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id(), pl = lane >> 3, qd = lane & 7;   // key pl of 4, dimensions 16 qd .. 16 qd + 15
        const int64_t wgi = (int64_t) it.get_group(0);
        const int64_t c = (wgi % ngr) * 4 + (int64_t) sg.get_group_linear_id(), rh = wgi / ngr, head = rh % hq, r = rh / hq;
        const int64_t wg = rh * nch + c;
        int si, p;
        s.at((int) r, si, p);
        const int64_t j0 = c * CH;
        if (j0 > p || c >= nch) return;
        const int64_t j1 = sycl::min<int64_t>(j0 + CH, (int64_t) p + 1);
        float qv[16];
        const float* qr = q + r * qstride + head * d + 16 * qd;
#pragma unroll
        for (int i = 0; i < 16; ++i) qv[i] = qr[i] * scale;
        const int64_t col = (head / rep) * d + 16 * qd;
        const sycl::half* K = s.k[si] + col;
        const sycl::half* V = s.v[si] + col;
        float m = -1e30f, l = 0.f, o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
        for (int64_t jb = j0; jb < j1; jb += 4) {
            const int64_t j = jb + pl;
            const bool ok = j < j1;
            float part = 0.f;
            if (ok) {
                const sycl::vec<sycl::half, 8>* kr = reinterpret_cast<const sycl::vec<sycl::half, 8>*>(K + j * nkv);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const sycl::vec<sycl::half, 8> kk = kr[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) part += qv[8 * u + t] * (float) kk[t];
                }
            }
            part += sycl::permute_group_by_xor(sg, part, 1);
            part += sycl::permute_group_by_xor(sg, part, 2);
            part += sycl::permute_group_by_xor(sg, part, 4);
            const float sc = ok ? part : -1e30f;
            float mg = sc;
            mg = sycl::fmax(mg, sycl::permute_group_by_xor(sg, mg, 8));
            mg = sycl::fmax(mg, sycl::permute_group_by_xor(sg, mg, 16));
            const float mn = sycl::fmax(m, mg);
            const float f = sycl::exp(m - mn), pj = ok ? sycl::exp(sc - mn) : 0.f;
            float ls = pj;
            ls += sycl::permute_group_by_xor(sg, ls, 8);
            ls += sycl::permute_group_by_xor(sg, ls, 16);
            l = l * f + ls;
            m = mn;
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] *= f;
            if (ok) {
                const sycl::vec<sycl::half, 8>* vr = reinterpret_cast<const sycl::vec<sycl::half, 8>*>(V + j * nkv);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const sycl::vec<sycl::half, 8> vv = vr[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) o[8 * u + t] += pj * (float) vv[t];
                }
            }
        }
        float* pp = scratch + wg * (d + 2);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = o[i];
            v += sycl::permute_group_by_xor(sg, v, 8);
            v += sycl::permute_group_by_xor(sg, v, 16);
            if (pl == 0) pp[2 + 16 * qd + i] = v;
        }
        if (lane == 0) {
            pp[0] = m;
            pp[1] = l;
        }
    });
    note(g, "attn", e1);
    auto e2 = g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * hq) * 32), sycl::range<1>(32)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int lane = (int) it.get_local_id(0);
        const int64_t rh = (int64_t) it.get_group(0), head = rh % hq, r = rh / hq;
        int si, p;
        s.at((int) r, si, p);
        const int64_t n = sycl::min<int64_t>(p / CH + 1, nch);
        const float* pp = scratch + rh * nch * (d + 2);
        float M = -1e30f;
        for (int64_t c = 0; c < n; ++c) M = sycl::fmax(M, pp[c * (d + 2)]);
        float L = 0.f;
        sycl::float4 O(0.f);
        for (int64_t c = 0; c < n; ++c) {
            const float f = sycl::exp(pp[c * (d + 2)] - M);
            L += pp[c * (d + 2) + 1] * f;
            O += *reinterpret_cast<const sycl::float4*>(pp + c * (d + 2) + 2 + 4 * lane) * f;
        }
        *reinterpret_cast<sycl::float4*>(out + r * hq * d + head * d + 4 * lane) = O * (1.0f / L);
    });
    note(g, "attn merge", e2);
    return 0;
    NS_CATCH
}

// a repacked matrix's n values (whole 256-blocks) to half for a prompt pass's GEMM: a work-item a 32-value chunk of a block
// (Q4_K: sub-block sb - the low nibbles of qs[32 (sb / 2) ..] for even sb, the high ones for odd; Q6_K: the products' lane plan)
int ns_llm_llama_silo_dequant_f16(ns_gpu* g, int type, const void* src, int64_t n, uint16_t* dst) {
    NS_TRY
    if ((type != 12 && type != 14) || n % QK != 0) return ns_fail("ns_llm_llama_silo_dequant_f16: Q4_K or Q6_K, whole blocks");
    const uint8_t* w = static_cast<const uint8_t*>(src);
    sycl::half* o = reinterpret_cast<sycl::half*>(dst);
    const std::size_t nb = (std::size_t) (n / QK), chunks = nb * 8;
    sycl::event e;
    if (type == 12) {
        e = g->q.parallel_for(sycl::range<1>(chunks), [=](sycl::id<1> id) {
            const std::size_t c = id[0], b = c / 8;
            const int sb = int(c % 8);
            const uint32_t* meta = reinterpret_cast<const uint32_t*>(w + nb * 128) + b * 5;
            const uint32_t dmw = meta[0], sm = meta[1 + sb / 2];
            const float d = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw & 0xffff)), dmin = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw >> 16));
            const float a = d * (float) ((sm >> (8 * (sb & 1))) & 0xff), m = dmin * (float) ((sm >> (16 + 8 * (sb & 1))) & 0xff);
            const sycl::int4* q = reinterpret_cast<const sycl::int4*>(w + b * 128 + 32 * (sb / 2));
            const int sh = 4 * (sb & 1);
            sycl::half* out = o + c * 32;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const sycl::int4 v = q[h];
                const uint32_t x[4] = {(uint32_t) v.x(), (uint32_t) v.y(), (uint32_t) v.z(), (uint32_t) v.w()};
#pragma unroll
                for (int i = 0; i < 16; ++i) out[16 * h + i] = (sycl::half) (a * (float) ((x[i / 4] >> (8 * (i % 4) + sh)) & 0xF) - m);
            }
        });
    } else {
        e = g->q.parallel_for(sycl::range<1>(chunks), [=](sycl::id<1> id) {
            const std::size_t c = id[0], b = c / 8;
            const WQ6K::W r = WQ6K::load(w, nb, b, int(c % 8));
            const uint32_t lo[4] = {(uint32_t) r.lo.x(), (uint32_t) r.lo.y(), (uint32_t) r.lo.z(), (uint32_t) r.lo.w()};
            const uint32_t hi[4] = {(uint32_t) r.hi.x(), (uint32_t) r.hi.y(), (uint32_t) r.hi.z(), (uint32_t) r.hi.w()};
            sycl::half* out = o + c * 32;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                out[i] = (sycl::half) (r.s0 * (float) ((int) ((lo[i / 4] >> (8 * (i % 4))) & 0xff) - 32));
                out[16 + i] = (sycl::half) (r.s1 * (float) ((int) ((hi[i / 4] >> (8 * (i % 4))) & 0xff) - 32));
            }
        });
    }
    note(g, "dequant f16", e);
    return 0;
    NS_CATCH
}

int ns_llm_llama_silo_profile_report(ns_gpu* g, double* total_ms) {
    NS_TRY
    std::vector<std::pair<const char*, sycl::event>> ev;
    {
        std::lock_guard<std::mutex> lk(prof().mu);
        ev.swap(prof().ev);
    }
    g->q.wait();
    std::map<std::string, std::pair<double, long>> by;
    double total = 0;
    for (auto& [op, e] : ev) {
        const double ns = (double) (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>());
        by[op].first += ns;
        by[op].second += 1;
        total += ns;
    }
    for (auto& [op, v] : by) std::fprintf(stderr, "[llama silo] %-14s %9.2f ms  %7ld calls  %8.2f us each\n", op.c_str(), v.first / 1e6, v.second, v.first / 1e3 / (double) v.second);
    if (total_ms) *total_ms = total / 1e6;
    return 0;
    NS_CATCH
}

}  // extern "C"
