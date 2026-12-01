// sam.cpp: the Unlimited-OCR / Unlimited-SVG silo's SAM attention (silo.h). SAM's attention adds decomposed relative
// positions to every score, so no stock flash attention takes it. The engine's own kernels (uocr.cpp) give a query a
// work-group and read every key from memory for it: Unlimited-SVG's 2048 view has four global blocks of 128 x 128 =
// 16384 positions, 9 of its 9.4 s to see a picture.
//  - sam_attn: a tile of 64 queries a work-group, the keys 32 at a time through local memory, a running softmax (the
//    windows and smaller grids);
//  - the global blocks go as two products on oneDNN (the engine: S = Q K^T, O = P V, float32) with this silo's row
//    softmax between them (sam_softmax_rows: the relative terms added by the key's row and column) - the relative terms
//    precomputed a query a row (sam_rel: q . Rh, q . Rw), V transposed for the second product (transpose).
// (A joint_matrix flash kernel - half products on XMX - was tried: 1.2 s a block and the image tokens 1.9e-2 off; the
// float32 products are both faster and exact.)
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <map>
#include <memory>
#include <mutex>

namespace {
constexpr int BQ = 64, BK = 32, DD = 64, WGS = 128;   // 41 KB of local memory a group
constexpr int64_t MAXSIDE = 256;

struct Scratch {
    float* rel = nullptr;      // [B][heads][N][Gh + Gw]
    size_t floats = 0;
};
std::mutex smu;
std::map<ns_gpu*, std::unique_ptr<Scratch>> scratch;

float* rel_buffer(ns_gpu* g, size_t floats) {
    auto& s = scratch[g];
    if (!s) s = std::make_unique<Scratch>();
    if (s->floats < floats) {
        // the old buffer's work first (sycl::free does not wait for queued work)
        g->q.wait();
        if (s->rel) sycl::free(s->rel, g->q);
        s->rel = sycl::malloc_device<float>(floats, g->q);
        if (!s->rel) throw std::runtime_error("unlimitedocr silo: no memory for SAM's relative terms");
        s->floats = floats;
    }
    return s->rel;
}

/* rel[b][h][n][r] = q . Rh[qy - r + Gh - 1] (r < Gh), q . Rw[qx - (r - Gh) + Gw - 1] */
void rel_terms(ns_gpu* g, const float* qkv, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, const float* rh, const float* rw, float* rel) {
    const int64_t N = Gh * Gw, C = heads * DD, row = 3 * C, R = Gh + Gw;
    g->q.parallel_for(sycl::range<1>((size_t) (B * heads * N * R)), [=](sycl::id<1> id) {
        const int64_t i = id[0], r = i % R, n = (i / R) % N, hd = (i / (R * N)) % heads, b = i / (R * N * heads);
        const int64_t qy = n / Gw, qx = n % Gw;
        const float* q = qkv + (b * N + n) * row + hd * DD;
        const float* tab = r < Gh ? rh + (qy - r + Gh - 1) * DD : rw + (qx - (r - Gh) + Gw - 1) * DD;
        float s = 0.0f;
        for (int d = 0; d < DD; ++d) s += q[d] * tab[d];
        rel[i] = s;
    });
}
}  // namespace

extern "C" {

int ns_image_unlimitedocr_silo_sam_attn_supported(ns_gpu*, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, int64_t D) {
    return D == DD && Gh >= 1 && Gw >= 1 && Gh <= MAXSIDE && Gw <= MAXSIDE && B >= 1 && heads >= 1 && heads <= 64 ? 1 : 0;
}

int ns_image_unlimitedocr_silo_sam_rel(ns_gpu* g, const float* qkv, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, int64_t D, const float* rh,
                                       const float* rw, float* rel) {
    NS_TRY
    if (!ns_image_unlimitedocr_silo_sam_attn_supported(g, B, Gh, Gw, heads, D)) return ns_fail("ns_image_unlimitedocr_silo_sam_rel: heads of 64, sides up to 256");
    rel_terms(g, qkv, B, Gh, Gw, heads, rh, rw, rel);
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_sam_softmax_rows(ns_gpu* g, float* s, int64_t M, int64_t N, const float* rel, int64_t Gh, int64_t Gw, float scale) {
    NS_TRY
    if (M < 1 || N != Gh * Gw || Gh > MAXSIDE || Gw > MAXSIDE) return ns_fail("ns_image_unlimitedocr_silo_sam_softmax_rows: a row is the grid's Gh x Gw keys");
    constexpr int W = 256;
    const int64_t R = Gh + Gw;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (M * W)), sycl::range<1>(W)), [=](sycl::nd_item<1> it) {
        const int64_t m = it.get_group(0);
        const int t = (int) it.get_local_id(0);
        float* sr = s + m * N;
        const float* rq = rel + m * R;
        float mx = -INFINITY;
        for (int64_t j = t; j < N; j += W) {
            const float v = sr[j] * scale + rq[j / Gw] + rq[Gh + j % Gw];
            sr[j] = v;
            mx = sycl::fmax(mx, v);
        }
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        float sum = 0.0f;
        for (int64_t j = t; j < N; j += W) {
            const float e = sycl::exp(sr[j] - mx);
            sr[j] = e;
            sum += e;
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sum;
        for (int64_t j = t; j < N; j += W) sr[j] *= inv;
    });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_transpose(ns_gpu* g, const float* x, int64_t rows, int64_t cols, int64_t stride, float* out) {
    NS_TRY
    if (rows < 1 || cols < 1 || stride < cols) return ns_fail("ns_image_unlimitedocr_silo_transpose: rows, cols at least 1, stride at least cols");
    constexpr int T = 16;
    const int64_t gr = (rows + T - 1) / T, gc = (cols + T - 1) / T;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> tile(sycl::range<2>(T, T + 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) (gr * T), (size_t) (gc * T)), sycl::range<2>(T, T)), [=](sycl::nd_item<2> it) {
            const int ly = (int) it.get_local_id(0), lx = (int) it.get_local_id(1);
            const int64_t r = it.get_group(0) * T + ly, c = it.get_group(1) * T + lx;
            tile[ly][lx] = (r < rows && c < cols) ? x[r * stride + c] : 0.0f;
            sycl::group_barrier(it.get_group());
            const int64_t oc = it.get_group(0) * T + lx, orow = it.get_group(1) * T + ly;
            if (orow < cols && oc < rows) out[orow * rows + oc] = tile[lx][ly];
        });
    });
    return 0;
    NS_CATCH
}

int ns_image_unlimitedocr_silo_sam_attn(ns_gpu* g, const float* qkv, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, int64_t D, const float* rh,
                                        const float* rw, float* out) {
    NS_TRY
    if (!ns_image_unlimitedocr_silo_sam_attn_supported(g, B, Gh, Gw, heads, D)) return ns_fail("ns_image_unlimitedocr_silo_sam_attn: heads of 64, sides up to 256");
    std::lock_guard<std::mutex> lock(smu);
    const int64_t N = Gh * Gw, C = heads * D, row = 3 * C, R = Gh + Gw;
    float* rel = rel_buffer(g, (size_t) (B * heads * N * R));
    rel_terms(g, qkv, B, Gh, Gw, heads, rh, rw, rel);
    const int64_t qtiles = (N + BQ - 1) / BQ;
    const float scale = 1.0f / sycl::sqrt((float) D);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> qs(sycl::range<2>(BQ, DD + 1), h);
        sycl::local_accessor<float, 2> ks(sycl::range<2>(BK, DD + 1), h);
        sycl::local_accessor<float, 2> vs(sycl::range<2>(BK, DD), h);
        sycl::local_accessor<float, 2> ps(sycl::range<2>(BQ, BK + 1), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (B * heads * qtiles * WGS)), sycl::range<1>(WGS)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int t = (int) it.get_local_id(0);
            const int64_t gi = it.get_group(0), qt = gi % qtiles, hd = (gi / qtiles) % heads, b = gi / (qtiles * heads);
            const auto sg = it.get_sub_group();
            const float* base = qkv + b * N * row;
            for (int e = t; e < BQ * DD; e += WGS) {
                const int qi = e / DD, d = e % DD;
                const int64_t n = qt * BQ + qi;
                qs[qi][d] = n < N ? base[n * row + hd * D + d] : 0.0f;
            }
            const int ql = t >> 1, part = t & 1;
            const int64_t qn = qt * BQ + ql;
            const float* relq = rel + ((b * heads + hd) * N + sycl::min(qn, N - 1)) * R;
            float acc[DD / 2];
            for (int i = 0; i < DD / 2; ++i) acc[i] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            for (int64_t k0 = 0; k0 < N; k0 += BK) {
                sycl::group_barrier(it.get_group());
                for (int e = t; e < BK * DD; e += WGS) {
                    const int kj = e / DD, d = e % DD;
                    const int64_t j = k0 + kj;
                    const bool in = j < N;
                    ks[kj][d] = in ? base[j * row + C + hd * D + d] : 0.0f;
                    vs[kj][d] = in ? base[j * row + 2 * C + hd * D + d] : 0.0f;
                }
                sycl::group_barrier(it.get_group());
                // this work-item's half of the tile's keys for its query
                float mt = -INFINITY;
                for (int jj = part * (BK / 2); jj < (part + 1) * (BK / 2); ++jj) {
                    const int64_t j = k0 + jj;
                    float s = -INFINITY;
                    if (j < N) {
                        float a = 0.0f;
                        for (int d = 0; d < DD; ++d) a += qs[ql][d] * ks[jj][d];
                        s = a * scale + relq[j / Gw] + relq[Gh + j % Gw];
                    }
                    ps[ql][jj] = s;
                    mt = sycl::fmax(mt, s);
                }
                mt = sycl::fmax(mt, sycl::permute_group_by_xor(sg, mt, 1));
                const float mn = sycl::fmax(m, mt);
                const float corr = sycl::exp(m - mn);   // 0 on the first tile
                float sum = 0.0f;
                for (int jj = part * (BK / 2); jj < (part + 1) * (BK / 2); ++jj) {
                    const float p = sycl::exp(ps[ql][jj] - mn);
                    ps[ql][jj] = p;
                    sum += p;
                }
                sum += sycl::permute_group_by_xor(sg, sum, 1);
                l = l * corr + sum;
                m = mn;
                sycl::group_barrier(it.get_group());
                for (int i = 0; i < DD / 2; ++i) acc[i] *= corr;
                for (int jj = 0; jj < BK; ++jj) {
                    const float p = ps[ql][jj];
                    for (int i = 0; i < DD / 2; ++i) acc[i] += p * vs[jj][part * (DD / 2) + i];
                }
            }
            if (qn < N) {
                float* o = out + (b * N + qn) * C + hd * D + part * (DD / 2);
                for (int i = 0; i < DD / 2; ++i) o[i] = acc[i] / l;
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
