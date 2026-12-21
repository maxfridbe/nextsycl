// tq.cpp: the glm5next silo's TurboQuant caches (silo.h "TurboQuant caches"; the design and the layout are
// crates/kvquant's and docs/kv-quant.md's). GLM-5.3's MLA caches one latent c [512] a token and layer (no rotary
// part): it is the key (scored against the absorbed query q~) and the value (u = sum p c) at once, so it has ONE
// rotation - the keys' role. A row: the latent rotated by a randomized Hadamard transform (512), each coordinate coded
// with the Lloyd-Max codebook of its distribution (2-6 or 8 bits), one float32 scale. Attention reads a row as the scale
// times a centroid in the rotated space: the absorbed queries rotated once before (ns_llm_glm5next_tq_rotate), the
// weighted latents u left in the rotated space and rotated back once after. The decode attention is a copy of the
// shared mla_dec (glm.cpp, which stays as it is) whose only change is the row's load: a lane's 32 values are its B
// aligned 4-byte words of codes and the row's scale. The prompt path gathers the selected rows to half
// (ns_llm_glm5next_tq_gather_h) for its GEMMs, as it does the q8 rows. The indexer's pooled keys (128) can be passed
// through a row's round trip in place (ns_llm_glm5next_tq_roundtrip): what a quantized pooled key would score, for the
// gate, kept as float32. Every loop has its arguments' bound.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace {

// a row's bytes: d x bits / 8 of codes (groups of 16 coordinates, a group's 16 x bits bits little-endian as `bits`
// 2-byte words; so 32 coordinates are `bits` whole 4-byte words with coordinate e at bit e x bits), then the scale
constexpr int64_t row_bytes(int64_t d, int b) { return d * b / 8 + 4; }

// code f (0..31) of the 32 coordinates whose codes are the words w (f a constant once unrolled: the branches fold)
template <int B>
inline uint32_t code_at(const uint32_t (&w)[B], int f) {
    const int off = f * B, j = off >> 5, sh = off & 31;
    uint32_t v = w[j] >> sh;
    if (sh + B > 32) v |= w[j + 1] << (32 - sh);
    return v & ((1u << B) - 1u);
}

// the B words of coordinates 32 k .. 32 k + 31 of a row (4-byte aligned: rows are 4-byte multiples, 32 B / 8 = 4 B bytes)
template <int B>
inline void words(const uint8_t* row, int k, uint32_t (&w)[B]) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(row + 4 * B * k);
#pragma unroll
    for (int j = 0; j < B; ++j) w[j] = p[j];
}

// the Walsh-Hadamard transform of v [D] in local memory by a work-group of D (D / 2 work-items a butterfly each step;
// all reach each barrier)
template <int D>
inline void fwht_wg(sycl::nd_item<1>& it, float* v, int lid) {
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

// one row x [D] (a work-group of D) rotated and coded: its code and centroid for this work-item's coordinate, the row's
// scale (every work-item), the codes packed into `row` when it is not null. v, code: local memory of D
template <int D, int B>
inline float code_row(sycl::nd_item<1>& it, float* v, uint8_t* code, float xv, const float* tab, uint8_t* row, float& cv) {
    const int lid = (int) it.get_local_id(0);
    const float inv_sqrt_d = 1.f / sycl::sqrt((float) D);
    v[lid] = xv * tab[lid];
    sycl::group_barrier(it.get_group());
    fwht_wg<D>(it, v, lid);
    const float y = v[lid] * inv_sqrt_d;
    const float nn = sycl::sqrt(sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>()));
    const float z = nn > 0.f ? y * (sycl::sqrt((float) D) / nn) : 0.f;
    constexpr int NL = 1 << B;
    int c = 0;
#pragma unroll
    for (int st = NL / 2; st >= 1; st /= 2) c += tab[D + NL + c + st - 1] < z ? st : 0;
    cv = tab[D + c];
    const float yc = sycl::reduce_over_group(it.get_group(), y * cv, sycl::plus<float>());
    const float cc = sycl::reduce_over_group(it.get_group(), cv * cv, sycl::plus<float>());
    const float s = cc > 0.f ? yc / cc : 0.f;
    if (row) {
        code[lid] = (uint8_t) c;
        sycl::group_barrier(it.get_group());
        if (lid < D / 16) {
            uint64_t w[2] = {0, 0};
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const uint64_t ce = code[16 * lid + e];
                const int off = e * B;
                if (off < 64) w[0] |= ce << off;
                if (off + B > 64) w[1] |= off >= 64 ? ce << (off - 64) : ce >> (64 - off);
            }
            uint16_t* o = reinterpret_cast<uint16_t*>(row + lid * 2 * B);
#pragma unroll
            for (int j = 0; j < B; ++j) o[j] = (uint16_t) (w[j / 4] >> (16 * (j % 4)));
        }
        if (lid == 0) *reinterpret_cast<float*>(row + D * B / 8) = s;
    }
    return s;
}

// x [n, D] into the rows at y (contiguous): a work-group a row
template <int D, int B>
void store(sycl::queue& q, const float* x, uint8_t* y, int64_t n, const float* tab) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> vl(sycl::range<1>(D), h);
        sycl::local_accessor<uint8_t, 1> code(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            float cv;
            code_row<D, B>(it, vl.get_multi_ptr<sycl::access::decorated::no>().get(), code.get_multi_ptr<sycl::access::decorated::no>().get(),
                           x[r * D + lid], tab, y + r * row_bytes(D, B), cv);
        });
    });
}

// x [n, D] in place: each row coded and decoded again (s c rotated back) - what a cached row of it reads as
template <int D, int B>
void roundtrip(sycl::queue& q, float* x, int64_t n, const float* tab) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> vl(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            float* vp = vl.get_multi_ptr<sycl::access::decorated::no>().get();
            float cv;
            const float s = code_row<D, B>(it, vp, nullptr, x[r * D + lid], tab, nullptr, cv);
            sycl::group_barrier(it.get_group());
            vp[lid] = s * cv;
            sycl::group_barrier(it.get_group());
            fwht_wg<D>(it, vp, lid);
            x[r * D + lid] = vp[lid] * (1.f / sycl::sqrt((float) D)) * tab[lid];
        });
    });
}

// n rows of D in place: y = H D x / sqrt(D), or back (x = D H y / sqrt(D))
template <int D>
void rotate(sycl::queue& q, float* x, int64_t n, const float* tab, bool inv) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> v(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            float* vp = v.get_multi_ptr<sycl::access::decorated::no>().get();
            const float xv = x[r * D + lid];
            vp[lid] = inv ? xv : xv * tab[lid];
            sycl::group_barrier(it.get_group());
            fwht_wg<D>(it, vp, lid);
            const float o = vp[lid] * (1.f / sycl::sqrt((float) D));
            x[r * D + lid] = inv ? o * tab[lid] : o;
        });
    });
}

constexpr int L = 512;

// out [n, 512] half (the rotated space) = rows idx[i] of src: a work-item 32 values (B words, 4 stores of 8 halves)
template <int B>
void gather_h(sycl::queue& q, const uint8_t* src, const int32_t* idx, sycl::half* out, int64_t n, const float* tab) {
    using h8 = sycl::vec<sycl::half, 8>;
    constexpr int NL = 1 << B;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cb(sycl::range<1>(NL), h);
        // a work-group: 16 rows' 16 work-items each
        const int64_t groups = (n + 15) / 16;
        h.parallel_for(sycl::nd_range<1>((size_t) (groups * 256), 256), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            for (int i = lid; i < NL; i += 256) cb[i] = tab[L + i];
            sycl::group_barrier(it.get_group());
            const int64_t r = it.get_group(0) * 16 + lid / 16;
            const int k = lid % 16;
            if (r >= n) return;
            const uint8_t* row = src + (int64_t) idx[r] * row_bytes(L, B);
            const float s = *reinterpret_cast<const float*>(row + L * B / 8);
            uint32_t w[B];
            words<B>(row, k, w);
            h8* o = reinterpret_cast<h8*>(out + r * L + 32 * k);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                h8 hv;
#pragma unroll
                for (int e = 0; e < 8; ++e) hv[e] = (sycl::half) (s * cb[code_at<B>(w, 8 * v + e)]);
                o[v] = hv;
            }
        });
    });
}

// glm.cpp's mla_dec (decode widths) over TurboQuant rows: a sub-group of 16 a cell at a time, each lane 32 of the
// latent's 512 (its B words of codes and the row's scale); the score a sub-group reduction, the weighted latents summed
// per sub-group over every 16th cell, then across the 16 through local memory. qa rotated already; u in the rotated
// space. A row's arithmetic does not depend on T: verify rows equal one-token passes.
template <int B>
void dec(sycl::queue& q, const float* qa, const uint8_t* c, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
         const int32_t* sel_cnt, int64_t K, const float* tab) {
    constexpr int SG = 16, NSG = 16, WG = SG * NSG, MAXN = 2560, DL = L / SG, U = 4, NL = 1 << B;
    static_assert(DL == 32, "a lane's 32 values: B words");
    constexpr int64_t RB = row_bytes(L, B);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(MAXN), h), part(sycl::range<1>(NSG * L), h), red(sycl::range<1>(2 * NSG), h),
            cbl(sycl::range<1>(NL), h);
        h.parallel_for(sycl::nd_range<1>(T * H * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int64_t t = it.get_group(0) / H, hd = it.get_group(0) % H;
            const int lid = it.get_local_id(0), lane = sg.get_local_id()[0], sgi = lid / SG;
            for (int i = lid; i < NL; i += WG) cbl[i] = tab[L + i];
            const float* cb = cbl.get_multi_ptr<sycl::access::decorated::no>().get();
            const int64_t p = pos0 + t;
            const int32_t ns = sel_cnt ? sel_cnt[t] : -1;
            const int64_t tail0 = 4 * ((p + 1) / 4);
            const int64_t n = ns < 0 ? p + 1 : 4 * (int64_t) ns + (p + 1 - tail0);
            auto cell = [&](int64_t i) -> int64_t {
                if (ns < 0) return i;
                if (i < 4 * (int64_t) ns) return 4 * (int64_t) sel[t * K + i / 4] + i % 4;
                return tail0 + (i - 4 * (int64_t) ns);
            };
            // a cell's scale and this lane's 32 centroids (the scale applied once a sum)
            auto load = [&](int64_t i, float (&x)[DL]) -> float {
                const uint8_t* row = c + cell(i) * RB;
                uint32_t w[B];
                words<B>(row, lane, w);
#pragma unroll
                for (int f = 0; f < DL; ++f) x[f] = cb[code_at<B>(w, f)];
                return *reinterpret_cast<const float*>(row + L * B / 8);
            };
            const float* qrow = qa + (t * H + hd) * L + lane * DL;
            float qv[DL];
#pragma unroll
            for (int f = 0; f < DL; ++f) qv[f] = qrow[f];
            sycl::group_barrier(it.get_group());   // the centroids in place
            float mx = -INFINITY;
            for (int64_t i0 = sgi; i0 < n; i0 += NSG * U) {
                float d[U];
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    d[k] = 0.f;
                    const int64_t i = i0 + k * NSG;
                    if (i < n) {
                        float x[DL];
                        const float s = load(i, x);
#pragma unroll
                        for (int f = 0; f < DL; ++f) d[k] += qv[f] * x[f];
                        d[k] *= s;
                    }
                }
#pragma unroll
                for (int k = 0; k < U; ++k) d[k] = sycl::reduce_over_group(sg, d[k], sycl::plus<float>()) * scale;
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    const int64_t i = i0 + k * NSG;
                    if (i < n) {
                        if (lane == 0) sc[i] = d[k];
                        mx = sycl::fmax(mx, d[k]);
                    }
                }
            }
            if (lane == 0) red[sgi] = mx;
            sycl::group_barrier(it.get_group());
            mx = -INFINITY;
            for (int k = 0; k < NSG; ++k) mx = sycl::fmax(mx, red[k]);
            float acc[DL] = {}, sk = 0.f;
            for (int64_t i0 = sgi; i0 < n; i0 += NSG * U) {
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    const int64_t i = i0 + k * NSG;
                    if (i < n) {
                        const float w = sycl::exp(sc[i] - mx);
                        sk += w;
                        float x[DL];
                        const float ws = w * load(i, x);
#pragma unroll
                        for (int f = 0; f < DL; ++f) acc[f] += ws * x[f];
                    }
                }
            }
#pragma unroll
            for (int f = 0; f < DL; ++f) part[sgi * L + lane * DL + f] = acc[f];
            if (lane == 0) red[NSG + sgi] = sk;
            sycl::group_barrier(it.get_group());
            float sum = 0.f;
            for (int k = 0; k < NSG; ++k) sum += red[NSG + k];
            for (int64_t r = lid; r < L; r += WG) {
                float v = 0.f;
                for (int k = 0; k < NSG; ++k) v += part[k * L + r];
                u[(t * H + hd) * L + r] = v / sum;
            }
        });
    });
}

#define NS_GLM_TQ_BITS(X) X(2) X(3) X(4) X(5) X(6) X(8)
}  // namespace

extern "C" {

int64_t ns_llm_glm5next_tq_row_bytes(int64_t d, int bits) {
    return row_bytes(d, bits);
}

int ns_llm_glm5next_tq_supported(int64_t d, int bits) {
    if (d != 512 && d != 128) return 0;
#define NS_X(B) if (bits == B) return 1;
    NS_GLM_TQ_BITS(NS_X)
#undef NS_X
    return 0;
}

int ns_llm_glm5next_tq_store(ns_gpu* g, int bits, const float* x, void* y, int64_t n, int64_t d, const float* tab) {
    NS_TRY
    if (n <= 0) return 0;
#define NS_X(B) \
    if (bits == B && d == 512) { store<512, B>(g->q, x, (uint8_t*) y, n, tab); return 0; } \
    if (bits == B && d == 128) { store<128, B>(g->q, x, (uint8_t*) y, n, tab); return 0; }
    NS_GLM_TQ_BITS(NS_X)
#undef NS_X
    return ns_fail("ns_llm_glm5next_tq_store: rows of 512 or 128 at 2-6 or 8 bits");
    NS_CATCH
}

int ns_llm_glm5next_tq_roundtrip(ns_gpu* g, int bits, float* x, int64_t n, int64_t d, const float* tab) {
    NS_TRY
    if (n <= 0) return 0;
#define NS_X(B) \
    if (bits == B && d == 512) { roundtrip<512, B>(g->q, x, n, tab); return 0; } \
    if (bits == B && d == 128) { roundtrip<128, B>(g->q, x, n, tab); return 0; }
    NS_GLM_TQ_BITS(NS_X)
#undef NS_X
    return ns_fail("ns_llm_glm5next_tq_roundtrip: rows of 512 or 128 at 2-6 or 8 bits");
    NS_CATCH
}

int ns_llm_glm5next_tq_rotate(ns_gpu* g, float* x, int64_t n, int64_t d, const float* tab, int inverse) {
    NS_TRY
    if (n <= 0) return 0;
    if (d == 512) rotate<512>(g->q, x, n, tab, inverse != 0);
    else if (d == 128) rotate<128>(g->q, x, n, tab, inverse != 0);
    else return ns_fail("ns_llm_glm5next_tq_rotate: rows of 512 or 128");
    return 0;
    NS_CATCH
}

int ns_llm_glm5next_tq_gather_h(ns_gpu* g, int bits, const void* src, const int32_t* idx, uint16_t* out, int64_t n, int64_t d, const float* tab) {
    NS_TRY
    if (d != 512) return ns_fail("ns_llm_glm5next_tq_gather_h: latent rows of 512");
    if (n <= 0) return 0;
#define NS_X(B) if (bits == B) { gather_h<B>(g->q, (const uint8_t*) src, idx, (sycl::half*) out, n, tab); return 0; }
    NS_GLM_TQ_BITS(NS_X)
#undef NS_X
    return ns_fail("ns_llm_glm5next_tq_gather_h: 2-6 or 8 bits");
    NS_CATCH
}

int ns_llm_glm5next_tq_attend(ns_gpu* g, int bits, const float* qa, const void* c, float* u, int64_t T, int64_t H, int64_t d, int64_t pos0, float scale,
                              const int32_t* sel, const int32_t* sel_cnt, int64_t K, const float* tab) {
    NS_TRY
    if (d != 512 || T < 1 || T > 8) return ns_fail("ns_llm_glm5next_tq_attend: latent width 512, 1..8 rows");
    if (pos0 + T > 2560 && !sel_cnt) return ns_fail("ns_llm_glm5next_tq_attend: a dense row past 2,560 tokens");
#define NS_X(B) if (bits == B) { dec<B>(g->q, qa, (const uint8_t*) c, u, T, H, pos0, scale, sel, sel_cnt, K, tab); return 0; }
    NS_GLM_TQ_BITS(NS_X)
#undef NS_X
    return ns_fail("ns_llm_glm5next_tq_attend: 2-6 or 8 bits");
    NS_CATCH
}

}  // extern "C"
