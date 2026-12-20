// tq.cpp: the nemochonk silo's TurboQuant caches (ncs.h "TurboQuant caches"; the design and the layout are
// crates/kvquant's and docs/kv-quant.md's): a key, value or indexer key rotated by a randomized Hadamard transform,
// each coordinate quantized with the Lloyd-Max codebook of its distribution (2-6 or 8 bits), one float32 scale a row.
// Attention reads the codes as the scale times a centroid in the rotated space: the queries are rotated once a row,
// the values' weighted sum is made in the rotated space and rotated back once (ns_ncs_tq_rotate). The attention and
// the indexer's scores are copies of the engine's own kernels (nc.cpp's attn_run and idx_score: the same work-groups,
// tiles, sums and merge) with the staging of a key / value row changed: codes decoded instead of halves read.
// Every kernel's range is its arguments' (no loop without a bound).
#include "ns.h"
#include "ns_internal.hpp"
#include "ncs.h"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using half = sycl::half;

// a row's bytes: d x bits / 8 of codes (groups of 16 coordinates, a group's 16 x bits bits little-endian as `bits`
// 2-byte words), then the float32 scale
constexpr int64_t row_bytes(int64_t d, int b) { return d * b / 8 + 4; }

// a group's 16 codes (16 B bits, at most 128) as two words: 4-byte loads at even bits (rows of 4-byte multiples, groups
// at 4-byte multiples), 2-byte loads at odd bits (a group starts 2-byte aligned)
struct Group {
    uint64_t lo, hi;
};
template <int B>
inline Group group_words(const uint8_t* g) {
    uint64_t w[2] = {0, 0};
    if constexpr (B % 2 == 0) {
#pragma unroll
        for (int j = 0; j < B / 2; ++j) w[j / 2] |= (uint64_t) reinterpret_cast<const uint32_t*>(g)[j] << (32 * (j % 2));
    } else {
#pragma unroll
        for (int j = 0; j < B; ++j) w[j / 4] |= (uint64_t) reinterpret_cast<const uint16_t*>(g)[j] << (16 * (j % 4));
    }
    return {w[0], w[1]};
}
// coordinate e's code (e a compile-time index once unrolled: the branches fold)
template <int B>
inline int code_at(const Group& w, int e) {
    const int off = e * B;
    constexpr uint64_t M = (1ull << B) - 1;
    if (off + B <= 64) return (int) ((w.lo >> off) & M);
    if (off >= 64) return (int) ((w.hi >> (off - 64)) & M);
    return (int) (((w.lo >> off) | (w.hi << (64 - off))) & M);
}

// the Walsh-Hadamard transform of v [D] in local memory, D / 2 work-items doing a butterfly each a step (every work-item
// of the group reaches each barrier)
template <int D>
inline void fwht(sycl::nd_item<1>& it, float* v, int lid) {
#pragma unroll
    for (int h = 1; h < D; h *= 2) {
        float a = 0.f, b = 0.f;
        int i = 0;
        if (lid < D / 2) {
            i = (lid / h) * 2 * h + lid % h;
            a = v[i];
            b = v[i + h];
        }
        sycl::group_barrier(it.get_group());
        if (lid < D / 2) {
            v[i] = a + b;
            v[i + h] = a - b;
        }
        sycl::group_barrier(it.get_group());
    }
}

// n vectors x [n][D] (row r at x + r * xs) quantized into rows row0.. of dst: a work-group of D a vector
template <int D, int B>
void store(sycl::queue& q, const float* x, int64_t xs, int64_t n, const float* tab, uint8_t* dst, int64_t row0) {
    constexpr int64_t RB = row_bytes(D, B);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> v(sycl::range<1>(D), h);
        sycl::local_accessor<uint8_t, 1> code(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            v[lid] = x[r * xs + lid] * tab[lid];
            sycl::group_barrier(it.get_group());
            fwht<D>(it, &v[0], lid);
            const float y = v[lid] * (1.f / sycl::sqrt((float) D));
            const float nn = sycl::sqrt(sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>()));
            const float z = nn > 0.f ? y * (sycl::sqrt((float) D) / nn) : 0.f;
            // how many bounds are below z: a binary search over the 2^B bounds (the last +inf)
            constexpr int NL = 1 << B;
            int c = 0;
#pragma unroll
            for (int st = NL / 2; st >= 1; st /= 2) c += tab[D + NL + c + st - 1] < z ? st : 0;
            const float cv = tab[D + c];
            const float yc = sycl::reduce_over_group(it.get_group(), y * cv, sycl::plus<float>());
            const float cc = sycl::reduce_over_group(it.get_group(), cv * cv, sycl::plus<float>());
            code[lid] = (uint8_t) c;
            sycl::group_barrier(it.get_group());
            uint8_t* row = dst + (row0 + r) * RB;
            if (lid < D / 16) {
                uint64_t w[2] = {0, 0};
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const uint64_t cc = code[16 * lid + e];
                    const int off = e * B;
                    if (off < 64) w[0] |= cc << off;
                    if (off + B > 64) w[1] |= off >= 64 ? cc << (off - 64) : cc >> (64 - off);
                }
                uint16_t* o = reinterpret_cast<uint16_t*>(row + lid * 2 * B);
#pragma unroll
                for (int j = 0; j < B; ++j) o[j] = (uint16_t) (w[j / 4] >> (16 * (j % 4)));
            }
            if (lid == 0) *reinterpret_cast<float*>(row + D * B / 8) = cc > 0.f ? yc / cc : 0.f;
        });
    });
}

// n vectors of D rotated (y = H D x / sqrt(D)) or back (x = D H y / sqrt(D)); in place allowed
template <int D>
void rotate(sycl::queue& q, const float* x, float* y, int64_t n, const float* tab, bool inverse) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> v(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float xv = x[r * D + lid];
            v[lid] = inverse ? xv : xv * tab[lid];
            sycl::group_barrier(it.get_group());
            fwht<D>(it, &v[0], lid);
            const float o = v[lid] * (1.f / sycl::sqrt((float) D));
            y[r * D + lid] = inverse ? o * tab[lid] : o;
        });
    });
}

// ---- MQA attention over quantized caches: nc.cpp's attn_run, copied; the staging decodes a tile's rows. q rotated by
// the keys' rotation, out in the values' rotated space (ns_ncs_tq_rotate back)
constexpr int AD = 256, ASG = 16, ATK = 16, AKS = AD + 8;

template <bool TIER, int KB, int VB>
void attn_run(sycl::queue& qu, const float* q, const uint8_t* kc, const uint8_t* vc, const uint8_t* kx, const uint8_t* vx, int64_t D, const int32_t* sel,
              int64_t K, int64_t T, int64_t p0, int64_t split, const float* ktab, const float* vtab, float* out, float* scratch) {
    constexpr int64_t RK = row_bytes(AD, KB), RV = row_bytes(AD, VB);
    const int64_t most = sel ? std::min<int64_t>(p0 + T, std::max<int64_t>(K, 1)) : p0 + T;
    const int64_t ns = (most + split - 1) / split;
    const float scale = 1.f / 16.f;
    constexpr int WG = ASG * 16;
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(16 * AD), h);
        sycl::local_accessor<half, 1> ks(sycl::range<1>(ATK * AKS), h);
        sycl::local_accessor<half, 1> vs(sycl::range<1>(ATK * AD), h);
        sycl::local_accessor<int32_t, 1> kidx(sycl::range<1>(ATK), h);
        constexpr int NK = 1 << KB, NV = 1 << VB;
        sycl::local_accessor<float, 1> cb(sycl::range<1>(NK + NV), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) (ns * WG)), sycl::range<2>(1, WG)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(ASG)]] {
            const int64_t t = it.get_group(0), sp = it.get_group(1);
            const int lid = (int) it.get_local_id(1), hd = lid / ASG, lane = lid % ASG;
            auto sg = it.get_sub_group();
            const int64_t c = p0 + t + 1;
            const bool picked = sel && c > K;
            const int64_t nk = picked ? K : c;
            const int64_t a = sp * split, b = sycl::min<int64_t>(nk, a + split);
            for (int i = lid; i < 16 * AD; i += WG) qs[i] = q[t * 16 * AD + i];
            for (int i = lid; i < NK + NV; i += WG) cb[i] = i < NK ? ktab[AD + i] : vtab[AD + i - NK];
            float m = -INFINITY, l = 0.f, acc[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = 0.f;
            for (int64_t k0 = a; k0 < b; k0 += ATK) {
                sycl::group_barrier(it.get_group());
                if (lid < ATK) kidx[lid] = k0 + lid < b ? (picked ? sel[t * K + k0 + lid] : (int32_t) (k0 + lid)) : -1;
                sycl::group_barrier(it.get_group());
                {   // stage the tile: work-item lid -> key lid / 16, its features' group lid % 16 decoded
                    const int kj = lid / 16, part = lid % 16;
                    const int32_t pos = kidx[kj];
                    float kv[16], vv[16];
#pragma unroll
                    for (int e = 0; e < 16; ++e) kv[e] = vv[e] = 0.f;
                    if (pos >= 0) {
                        const uint8_t* kr;
                        const uint8_t* vr;
                        if constexpr (TIER) {
                            const bool far = pos >= D;
                            const int64_t pp = far ? (int64_t) pos - D : (int64_t) pos;
                            kr = (far ? kx : kc) + pp * RK;
                            vr = (far ? vx : vc) + pp * RV;
                        } else {
                            kr = kc + (int64_t) pos * RK;
                            vr = vc + (int64_t) pos * RV;
                        }
                        const Group wk = group_words<KB>(kr + part * 2 * KB), wv = group_words<VB>(vr + part * 2 * VB);
                        const float sk = *reinterpret_cast<const float*>(kr + AD * KB / 8), sv = *reinterpret_cast<const float*>(vr + AD * VB / 8);
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            kv[e] = sk * cb[code_at<KB>(wk, e)];
                            vv[e] = sv * cb[NK + code_at<VB>(wv, e)];
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        ks[kj * AKS + 16 * part + e] = (half) kv[e];
                        vs[kj * AD + 16 * part + e] = (half) vv[e];
                    }
                }
                sycl::group_barrier(it.get_group());
                float s = 0.f;
                const float* qh = &qs[hd * AD];
                const half* kr = &ks[lane * AKS];
                for (int d = 0; d < AD; ++d) s += qh[d] * (float) kr[d];
                s = kidx[lane] >= 0 ? s * scale : -INFINITY;
                const float mt = sycl::reduce_over_group(sg, s, sycl::maximum<float>());
                const float mn = sycl::fmax(m, mt);
                if (mn == -INFINITY) continue;
                const float p = sycl::exp(s - mn), corr = sycl::exp(m - mn);
                l = l * corr + sycl::reduce_over_group(sg, p, sycl::plus<float>());
#pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] *= corr;
                for (int j = 0; j < ATK; ++j) {
                    const float pj = sycl::select_from_group(sg, p, j);
                    const half* vr = &vs[j * AD + 16 * lane];
#pragma unroll
                    for (int e = 0; e < 16; ++e) acc[e] += pj * (float) vr[e];
                }
                m = mn;
            }
            float* part = scratch + ((t * ns + sp) * 16 + hd) * (AD + 2);
            if (lane == 0) {
                part[AD] = m;
                part[AD + 1] = l;
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) part[16 * lane + e] = acc[e];
        });
    });
    qu.parallel_for(sycl::range<3>((size_t) T, 16, AD), [=](sycl::id<3> id) {
        const int64_t t = id[0], hd = id[1], d = id[2];
        float M = -INFINITY;
        for (int64_t r = 0; r < ns; ++r) M = sycl::fmax(M, scratch[((t * ns + r) * 16 + hd) * (AD + 2) + AD]);
        float num = 0.f, den = 0.f;
        for (int64_t r = 0; r < ns; ++r) {
            const float* part = scratch + ((t * ns + r) * 16 + hd) * (AD + 2);
            if (part[AD] == -INFINITY) continue;
            const float f = sycl::exp(part[AD] - M);
            num += f * part[d];
            den += f * part[AD + 1];
        }
        out[(t * 16 + hd) * AD + d] = den > 0.f ? num / den : 0.f;
    });
}

// ---- the DSA indexer's scores over quantized keys: nc.cpp's idx_score (one key a work-item, RB rows a work-group, the
// head count at compile time), copied; a key's 128 codes decoded a group of 16 at a time, its scale applied to each
// head's product before the relu. q rotated by the indexer keys' rotation.
template <int H, int B, int RB>
void idx_score(sycl::queue& qu, const float* q, const float* w, const uint8_t* ik, const float* itab, float* score, int64_t t0, int64_t R, int64_t n,
               int64_t ld, int64_t p0, float wscale) {
    constexpr int WG = 256, DI = 128;
    constexpr int64_t RI = row_bytes(DI, B);
    const int64_t rb = (R + RB - 1) / RB, kb = (n + WG - 1) / WG;
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(RB * H * DI), h);
        sycl::local_accessor<float, 1> ws(sycl::range<1>(RB * H), h);
        constexpr int NL = 1 << B;
        sycl::local_accessor<float, 1> cb(sycl::range<1>(NL), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) rb, (size_t) (kb * WG)), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
            const int64_t r0 = it.get_group(0) * RB;
            const int lid = (int) it.get_local_id(1);
            for (int i = lid; i < RB * H * DI; i += WG) {
                const int r = i / (H * DI), hh = (i / DI) % H, d = i % DI;
                qs[i] = r0 + r < R ? q[((t0 + r0 + r) * H + hh) * DI + d] : 0.f;
            }
            for (int i = lid; i < RB * H; i += WG) {
                const int r = i / H, hh = i % H;
                ws[i] = r0 + r < R ? w[(t0 + r0 + r) * H + hh] * wscale : 0.f;
            }
            for (int i = lid; i < NL; i += WG) cb[i] = itab[DI + i];
            sycl::group_barrier(it.get_group());
            const int64_t s = it.get_group(1) * (int64_t) WG + lid;
            if (s >= n) return;
            float acc[RB][H];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int hh = 0; hh < H; ++hh) acc[r][hh] = 0.f;
            const uint8_t* kr = ik + s * RI;
            for (int g = 0; g < DI / 16; ++g) {
                const Group wd = group_words<B>(kr + g * 2 * B);
                float kf[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) kf[e] = cb[code_at<B>(wd, e)];
#pragma unroll
                for (int r = 0; r < RB; ++r)
#pragma unroll
                    for (int hh = 0; hh < H; ++hh) {
                        float a = acc[r][hh];
#pragma unroll
                        for (int e = 0; e < 16; ++e) a += qs[(r * H + hh) * DI + 16 * g + e] * kf[e];
                        acc[r][hh] = a;
                    }
            }
            const float sk = *reinterpret_cast<const float*>(kr + DI * B / 8);
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                if (r0 + r >= R) continue;
                const int64_t t = t0 + r0 + r;
                float sc = 0.f;
#pragma unroll
                for (int hh = 0; hh < H; ++hh) sc += sycl::fmax(acc[r][hh] * sk, 0.f) * ws[r * H + hh];
                score[(r0 + r) * ld + s] = s <= p0 + t ? sc : -INFINITY;
            }
        });
    });
}

template <bool TIER>
int attn_bits(sycl::queue& qu, int kb, int vb, const float* q, const void* kc, const void* vc, const void* kx, const void* vx, int64_t D, const int32_t* sel,
              int64_t K, int64_t T, int64_t p0, int64_t split, const float* ktab, const float* vtab, float* out, float* scratch) {
    const auto* k8 = (const uint8_t*) kc;
    const auto* v8 = (const uint8_t*) vc;
    const auto* kx8 = (const uint8_t*) kx;
    const auto* vx8 = (const uint8_t*) vx;
#define NS_TQ_ATTN(KB, VB) \
    if (kb == KB && vb == VB) { attn_run<TIER, KB, VB>(qu, q, k8, v8, kx8, vx8, D, sel, K, T, p0, split, ktab, vtab, out, scratch); return 0; }
    // the same bits, and keys / values a step or two apart
    NS_TQ_ATTN(2, 2) NS_TQ_ATTN(3, 3) NS_TQ_ATTN(4, 4) NS_TQ_ATTN(5, 5) NS_TQ_ATTN(6, 6) NS_TQ_ATTN(8, 8)
    NS_TQ_ATTN(3, 2) NS_TQ_ATTN(4, 2) NS_TQ_ATTN(4, 3) NS_TQ_ATTN(5, 3) NS_TQ_ATTN(5, 4) NS_TQ_ATTN(6, 4) NS_TQ_ATTN(6, 5) NS_TQ_ATTN(8, 6)
    NS_TQ_ATTN(2, 3) NS_TQ_ATTN(2, 4) NS_TQ_ATTN(3, 4) NS_TQ_ATTN(3, 5) NS_TQ_ATTN(4, 5) NS_TQ_ATTN(4, 6) NS_TQ_ATTN(5, 6) NS_TQ_ATTN(6, 8)
#undef NS_TQ_ATTN
    return ns_fail("ns_ncs_tq_attn: no kernel for these keys' / values' bits (the same, or a step or two apart, of 2-6 and 8)");
}
}  // namespace

extern "C" {

int64_t ns_ncs_tq_row_bytes(int64_t d, int bits) {
    return row_bytes(d, bits);
}

int ns_ncs_tq_store(ns_gpu* g, const float* x, int64_t xs, int64_t n, int64_t d, int bits, const float* tab, void* dst, int64_t row0) {
    NS_TRY
    if (n <= 0) return 0;
    auto* o = (uint8_t*) dst;
#define NS_TQ_STORE(D, B) \
    if (d == D && bits == B) { store<D, B>(g->q, x, xs, n, tab, o, row0); return 0; }
    NS_TQ_STORE(256, 2) NS_TQ_STORE(256, 3) NS_TQ_STORE(256, 4) NS_TQ_STORE(256, 5) NS_TQ_STORE(256, 6) NS_TQ_STORE(256, 8)
    NS_TQ_STORE(128, 2) NS_TQ_STORE(128, 3) NS_TQ_STORE(128, 4) NS_TQ_STORE(128, 5) NS_TQ_STORE(128, 6) NS_TQ_STORE(128, 8)
#undef NS_TQ_STORE
    return ns_fail("ns_ncs_tq_store: rows of 128 or 256 at 2-6 or 8 bits");
    NS_CATCH
}

int ns_ncs_tq_rotate(ns_gpu* g, const float* x, float* y, int64_t n, int64_t d, const float* tab, int inverse) {
    NS_TRY
    if (n <= 0) return 0;
    if (d == 256) rotate<256>(g->q, x, y, n, tab, inverse != 0);
    else if (d == 128) rotate<128>(g->q, x, y, n, tab, inverse != 0);
    else return ns_fail("ns_ncs_tq_rotate: vectors of 128 or 256");
    return 0;
    NS_CATCH
}

int ns_ncs_f16_rows(ns_gpu* g, const float* x, int64_t n, int64_t d, void* dst, int64_t row0) {
    NS_TRY
    if (n <= 0) return 0;
    half* o = (half*) dst;
    g->q.parallel_for(sycl::range<2>((size_t) n, (size_t) d), [=](sycl::id<2> id) { o[(row0 + id[0]) * d + id[1]] = (half) x[id[0] * d + id[1]]; });
    return 0;
    NS_CATCH
}

int ns_ncs_tq_attn(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, const void* kx, const void* vx, int64_t D, const int32_t* sel,
                   int64_t K, int64_t T, int64_t Hq, int64_t p0, int64_t split, const float* ktab, const float* vtab, float* out, float* scratch) {
    NS_TRY
    if (Hq != 16) return ns_fail("ns_ncs_tq_attn: 16 query heads only");
    if (split <= 0 || split % ATK != 0) return ns_fail("ns_ncs_tq_attn: runs of whole 16-key tiles");
    if (T <= 0) return 0;
    if (kx) return attn_bits<true>(g->q, kb, vb, q, kc, vc, kx, vx, D, sel, K, T, p0, split, ktab, vtab, out, scratch);
    return attn_bits<false>(g->q, kb, vb, q, kc, vc, nullptr, nullptr, 0, sel, K, T, p0, split, ktab, vtab, out, scratch);
    NS_CATCH
}

int ns_ncs_tq_idx_score(ns_gpu* g, int bits, const float* q, const float* w, const void* ikc, const float* itab, float* score, int64_t t0, int64_t R,
                        int64_t Hi, int64_t n, int64_t ld, int64_t p0, float wscale) {
    NS_TRY
    if (R <= 0 || n <= 0) return 0;
    const auto* ik = (const uint8_t*) ikc;
#define NS_TQ_IDX(H, B) \
    if (Hi == H && bits == B) { idx_score<H, B, 8>(g->q, q, w, ik, itab, score, t0, R, n, ld, p0, wscale); return 0; }
    NS_TQ_IDX(4, 2) NS_TQ_IDX(4, 3) NS_TQ_IDX(4, 4) NS_TQ_IDX(4, 5) NS_TQ_IDX(4, 6) NS_TQ_IDX(4, 8)
#undef NS_TQ_IDX
    return ns_fail("ns_ncs_tq_idx_score: 4 indexer heads at 2-6 or 8 bits");
    NS_CATCH
}

int ns_ncs_tq_gather(ns_gpu* g, const void* kx, const void* vx, int64_t D, const int32_t* list, int64_t n, void* ks, void* vs, int64_t rk, int64_t rv) {
    NS_TRY
    if (n <= 0) return 0;
    if (rk % 4 || rv % 4) return ns_fail("ns_ncs_tq_gather: rows of whole 4-byte words");
    const auto* kw = (const uint32_t*) kx;
    const auto* vw = (const uint32_t*) vx;
    auto* kd = (uint32_t*) ks;
    auto* vd = (uint32_t*) vs;
    const int64_t wk = rk / 4, wv = rv / 4;
    g->q.parallel_for(sycl::range<2>((size_t) n, (size_t) (wk + wv)), [=](sycl::id<2> id) {
        const int64_t s = id[0], i = id[1];
        const int64_t p = (int64_t) list[s] - D;
        if (i < wk) kd[s * wk + i] = kw[p * wk + i];
        else vd[s * wv + i - wk] = vw[p * wv + i - wk];
    });
    return 0;
    NS_CATCH
}
}  // extern "C"
