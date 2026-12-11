// idx.cpp: the qwen4 silo's indexer for prompt passes (q4s.h) - the pool scores of many rows at once, blocked.
// The engine's kernel (kernels/llm/qwen4/q4.cpp ns_q4_idx_score) runs a work-item a (row, pool) that reads its row's 4 x 128
// query floats from global memory for every one of its 512 products: at a 200K prompt the scores are ~5e12 products a QSA
// layer and that kernel ran them at a small fraction of the card's float rate. Here a work-group takes a tile of 64 rows x
// 64 pools, the tile's query values and pooled keys staged in local memory 32 inputs at a time, a work-item 4 rows x 4 pools x
// the 4 heads in registers. Each (row, pool, head) sum is still one work-item's, over the inputs in order, with the same
// statement (`acc += q * k`): the scores are the engine's bit for bit, so the top-k picks the same pools.
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <limits>

namespace q4s_i {
using half = sycl::half;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
constexpr int H = 4, D = 128;                // indexer heads, head dim
constexpr int SG = 16;                       // lanes: consecutive pools
constexpr int JJ = 4, RR = 4;                // a work-item's pools (SG apart) and rows
constexpr int NSG = 16;                      // sub-groups a work-group: rows
constexpr int TJ = SG * JJ, TR = NSG * RR;   // the tile: 64 pools x 64 rows
constexpr int DC = 32;                       // inputs staged at a time
constexpr int KLD = TJ + 1;                  // the staged keys' row (padded: the stores of a row's inputs hit distinct banks)
}  // namespace q4s_i

extern "C" {

int ns_q4s_idx_score_tiled_supported(int64_t H, int64_t D) {
    return H == q4s_i::H && D == q4s_i::D;
}

int ns_q4s_idx_score_tiled(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, int64_t Hh, int64_t Dd,
                           float scale) {
    NS_TRY
    using namespace q4s_i;
    if (T <= 0 || n <= 0) return 0;
    if (!ns_q4s_idx_score_tiled_supported(Hh, Dd)) return ns_fail("ns_q4s_idx_score_tiled: 4 heads of 128");
    const half* pk = static_cast<const half*>(pooled);
    const int64_t nrt = (T + TR - 1) / TR, njt = (n + TJ - 1) / TJ;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(TR * H * DC), h);   // [row][head][input]
        sycl::local_accessor<float, 1> ks(sycl::range<1>(DC * KLD), h);      // [input][pool]
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nrt, (size_t) njt * SG * NSG), sycl::range<2>(1, SG * NSG)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int64_t rt = it.get_group(0), jt = it.get_group(1);
            const int lid = it.get_local_id(1), lane = lid % SG, sg = lid / SG;
            const int64_t r0 = rt * TR, j0 = jt * TJ;
            // the pools the tile's last row sees: a tile past them is all -inf
            const int64_t rl = sycl::min<int64_t>(T, r0 + TR) - 1;
            const int64_t nv_last = (p0 + rl + 1) / 4;
            const bool live = j0 < nv_last;
            float acc[RR][JJ][H];
            for (int a = 0; a < RR; ++a)
                for (int b = 0; b < JJ; ++b)
                    for (int c = 0; c < H; ++c) acc[a][b][c] = 0.0f;
            if (live) {
                for (int i0 = 0; i0 < D; i0 += DC) {
                    // stage: queries [TR][H][DC] (rows past T: 0), keys [DC][TJ] as float (pools past n: 0)
                    for (int e = lid; e < TR * H * DC; e += SG * NSG) {
                        const int r = e / (H * DC), hh = (e / DC) % H, i = e % DC;
                        const int64_t t = r0 + r;
                        qs[e] = t < T ? qi[(t * H + hh) * D + i0 + i] : 0.0f;
                    }
                    for (int e = lid; e < DC * TJ; e += SG * NSG) {
                        const int j = e / DC, i = e % DC;   // read along the key's inputs
                        const int64_t jj = j0 + j;
                        ks[i * KLD + j] = jj < n ? (float) pk[jj * D + i0 + i] : 0.0f;
                    }
                    sycl::group_barrier(it.get_group());
                    for (int i = 0; i < DC; ++i) {
                        float kv[JJ];
                        for (int b = 0; b < JJ; ++b) kv[b] = ks[i * KLD + b * SG + lane];
                        for (int a = 0; a < RR; ++a) {
                            const int r = sg * RR + a;
                            for (int c = 0; c < H; ++c) {
                                const float q = qs[(r * H + c) * DC + i];
                                for (int b = 0; b < JJ; ++b) acc[a][b][c] += q * kv[b];
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            for (int a = 0; a < RR; ++a) {
                const int64_t t = r0 + sg * RR + a;
                if (t >= T) continue;
                const int64_t nv = (p0 + t + 1) / 4;
                for (int b = 0; b < JJ; ++b) {
                    const int64_t j = j0 + b * SG + lane;
                    if (j >= n) continue;
                    float s = NEG_INF;
                    if (j < nv) {
                        s = 0.0f;
                        for (int c = 0; c < H; ++c) s += acc[a][b][c] > 0.0f ? acc[a][b][c] : 0.0f;
                        s *= scale;
                    }
                    score[t * ld + j] = s;
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

// The blocked scores with the query values in registers: ns_q4s_idx_score_tiled reads 16 query values from local memory for
// every 64 products (a work-item's 4 rows x 4 heads, then 4 pools each), and the local memory, not the arithmetic, set its
// rate. Here a lane holds inputs i0 + lane and i0 + 16 + lane of its sub-group's 4 rows x 4 heads, read from global memory
// (whole lines), and the products take them by a sub-group broadcast of a constant lane (a register region). The keys are
// staged as before. Each (row, pool, head) sum is one work-item's over the inputs in order, the same statement: bit for bit.
int ns_q4s_idx_score_tiled2(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, int64_t Hh, int64_t Dd,
                            float scale) {
    NS_TRY
    using namespace q4s_i;
    if (T <= 0 || n <= 0) return 0;
    if (!ns_q4s_idx_score_tiled_supported(Hh, Dd)) return ns_fail("ns_q4s_idx_score_tiled2: 4 heads of 128");
    const half* pk = static_cast<const half*>(pooled);
    const int64_t nrt = (T + TR - 1) / TR, njt = (n + TJ - 1) / TJ;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ks(sycl::range<1>(DC * KLD), h);      // [input][pool]
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nrt, (size_t) njt * SG * NSG), sycl::range<2>(1, SG * NSG)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sgp = it.get_sub_group();
            const int64_t rt = it.get_group(0), jt = it.get_group(1);
            const int lid = it.get_local_id(1), lane = lid % SG, sg = lid / SG;
            const int64_t r0 = rt * TR, j0 = jt * TJ;
            const int64_t rl = sycl::min<int64_t>(T, r0 + TR) - 1;
            const int64_t nv_last = (p0 + rl + 1) / 4;
            const bool live = j0 < nv_last;
            float acc[RR][JJ][H];
            for (int a = 0; a < RR; ++a)
                for (int b = 0; b < JJ; ++b)
                    for (int c = 0; c < H; ++c) acc[a][b][c] = 0.0f;
            if (live) {
                for (int i0 = 0; i0 < D; i0 += DC) {
                    float qr[RR][H][DC / SG];
                    for (int a = 0; a < RR; ++a) {
                        const int64_t t = r0 + sg * RR + a;
                        for (int c = 0; c < H; ++c)
                            for (int u = 0; u < DC / SG; ++u) qr[a][c][u] = t < T ? qi[(t * H + c) * D + i0 + u * SG + lane] : 0.0f;
                    }
                    for (int e = lid; e < DC * TJ; e += SG * NSG) {
                        const int j = e / DC, i = e % DC;
                        const int64_t jj = j0 + j;
                        ks[i * KLD + j] = jj < n ? (float) pk[jj * D + i0 + i] : 0.0f;
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int i = 0; i < DC; ++i) {
                        float kv[JJ];
                        for (int b = 0; b < JJ; ++b) kv[b] = ks[i * KLD + b * SG + lane];
                        for (int a = 0; a < RR; ++a)
                            for (int c = 0; c < H; ++c) {
                                const float q = sycl::group_broadcast(sgp, qr[a][c][i / SG], i % SG);
                                for (int b = 0; b < JJ; ++b) acc[a][b][c] += q * kv[b];
                            }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            for (int a = 0; a < RR; ++a) {
                const int64_t t = r0 + sg * RR + a;
                if (t >= T) continue;
                const int64_t nv = (p0 + t + 1) / 4;
                for (int b = 0; b < JJ; ++b) {
                    const int64_t j = j0 + b * SG + lane;
                    if (j >= n) continue;
                    float s = NEG_INF;
                    if (j < nv) {
                        s = 0.0f;
                        for (int c = 0; c < H; ++c) s += acc[a][b][c] > 0.0f ? acc[a][b][c] : 0.0f;
                        s *= scale;
                    }
                    score[t * ld + j] = s;
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

// The scores of a few rows (decode, verify: T <= 8): a work-item a pool for every row, the rows' queries in local memory
// (the engine's kernel read them from global memory for every product), the key read once for all rows; the first
// position p0, or (pp not null: a recorded pass) pp[0]. Each (row, pool, head) sum over the inputs in order, the
// engine's statement: its scores bit for bit.
int ns_q4s_idx_score_dec(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t Hh,
                         int64_t Dd, float scale) {
    NS_TRY
    using namespace q4s_i;
    if (T <= 0 || n <= 0) return 0;
    if (T > 8 || !ns_q4s_idx_score_tiled_supported(Hh, Dd)) return ns_fail("ns_q4s_idx_score_dec: at most 8 rows, 4 heads of 128");
    const half* pk = static_cast<const half*>(pooled);
    constexpr int WG = 64;
    const int64_t groups = (n + WG - 1) / WG;
    const int Tn = (int) T;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(8 * H * D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) {
            const int lid = it.get_local_id(0);
            for (int e = lid; e < Tn * H * D; e += WG) qs[e] = qi[e];
            sycl::group_barrier(it.get_group());
            const int64_t j = it.get_global_id(0);
            if (j >= n) return;
            const int64_t base = pp ? pp[0] : p0;
            float acc[8][H];
            for (int t = 0; t < 8; ++t)
                for (int c = 0; c < H; ++c) acc[t][c] = 0.0f;
            const half* kr = pk + j * D;
            for (int i = 0; i < D; ++i) {
                const float kv = (float) kr[i];
                for (int t = 0; t < 8; ++t) {
                    if (t >= Tn) break;
                    for (int c = 0; c < H; ++c) acc[t][c] += qs[(t * H + c) * D + i] * kv;
                }
            }
            for (int t = 0; t < Tn; ++t) {
                const int64_t nv = (base + t + 1) / 4;
                float s = NEG_INF;
                if (j < nv) {
                    s = 0.0f;
                    for (int c = 0; c < H; ++c) s += acc[t][c] > 0.0f ? acc[t][c] : 0.0f;
                    s *= scale;
                }
                score[t * ld + j] = s;
            }
        });
    });
    return 0;
    NS_CATCH
}

// The scores of a few rows again (T <= 8), the queries' local-memory reads shared by P pools: ns_q4s_idx_score_dec reads a
// query value from local memory for every product (T x 4 x 128 a pool), and at a long context that traffic, not the keys,
// set its time (B70 224K: 0.17 ms a layer and row for 56K pools, ~80 GB/s of keys). Here a work-item takes P pools (a
// sub-group's lanes P strides of 16 apart), reads each query value once for its P pools and the keys 4 halves at a time.
// Each (row, pool, head) sum is still one work-item's, over the inputs in order, the same statement: bit for bit.
}  // extern "C"

namespace q4s_i {
template <int TT, int P>
void score_dec2(sycl::queue& q, const float* qi, const half* pk, float* score, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, float scale) {
    constexpr int WG = 128, SGZ = 16, CH = 4;
    const int64_t per_wg = (int64_t) WG * P;
    const int64_t groups = (n + per_wg - 1) / per_wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(TT * H * D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            const int lid = (int) it.get_local_id(0);
            for (int e = lid; e < TT * H * D; e += WG) qs[e] = qi[e];
            sycl::group_barrier(it.get_group());
            // the item's pools: sub-group sg's block of SGZ * P pools, lane + SGZ p
            const int sg = lid / SGZ, lane = lid % SGZ;
            const int64_t j0 = it.get_group(0) * per_wg + (int64_t) sg * SGZ * P + lane;
            const int64_t base = pp ? pp[0] : p0;
            float acc[P][TT][H];
            for (int b = 0; b < P; ++b)
                for (int t = 0; t < TT; ++t)
                    for (int c = 0; c < H; ++c) acc[b][t][c] = 0.0f;
            const sycl::vec<sycl::half, CH>* kr[P];
            bool in[P];
            for (int b = 0; b < P; ++b) {
                const int64_t j = j0 + b * SGZ;
                in[b] = j < n;
                kr[b] = reinterpret_cast<const sycl::vec<sycl::half, CH>*>(pk + (in[b] ? j : 0) * D);
            }
            for (int i0 = 0; i0 < D; i0 += CH) {
                float kf[P][CH];
                for (int b = 0; b < P; ++b) {
                    const sycl::vec<sycl::half, CH> v = kr[b][i0 / CH];
                    for (int e = 0; e < CH; ++e) kf[b][e] = (float) v[e];
                }
                for (int e = 0; e < CH; ++e)
                    for (int t = 0; t < TT; ++t)
                        for (int c = 0; c < H; ++c) {
                            const float qv = qs[(t * H + c) * D + i0 + e];
                            for (int b = 0; b < P; ++b) acc[b][t][c] += qv * kf[b][e];
                        }
            }
            for (int b = 0; b < P; ++b) {
                if (!in[b]) continue;
                const int64_t j = j0 + b * SGZ;
                for (int t = 0; t < TT; ++t) {
                    const int64_t nv = (base + t + 1) / 4;
                    float s = NEG_INF;
                    if (j < nv) {
                        s = 0.0f;
                        for (int c = 0; c < H; ++c) s += acc[b][t][c] > 0.0f ? acc[b][t][c] : 0.0f;
                        s *= scale;
                    }
                    score[t * ld + j] = s;
                }
            }
        });
    });
}

template <int TT>
void score_dec2_p(sycl::queue& q, int64_t P, const float* qi, const half* pk, float* score, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, float scale) {
    // (B70 224K: one row 0.59 ms a pass at 8, 0.44 at 4; a 4-row pass at 4 kept 64 sums a lane and ran 9.3 ms - spilled)
    if (P <= 0) P = TT <= 3 ? 4 : TT <= 5 ? 2 : 1;
    if (P >= 8 && TT <= 2) score_dec2<TT, 8>(q, qi, pk, score, n, ld, p0, pp, scale);
    else if (P >= 4 && TT <= 4) score_dec2<TT, 4>(q, qi, pk, score, n, ld, p0, pp, scale);
    else if (P >= 2) score_dec2<TT, 2>(q, qi, pk, score, n, ld, p0, pp, scale);
    else score_dec2<TT, 1>(q, qi, pk, score, n, ld, p0, pp, scale);
}
}  // namespace q4s_i

extern "C" {

int ns_q4s_idx_score_dec2(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t Hh,
                          int64_t Dd, float scale, int64_t P) {
    NS_TRY
    using namespace q4s_i;
    if (T <= 0 || n <= 0) return 0;
    if (T > 8 || !ns_q4s_idx_score_tiled_supported(Hh, Dd)) return ns_fail("ns_q4s_idx_score_dec2: at most 8 rows, 4 heads of 128");
    const half* pk = static_cast<const half*>(pooled);
    sycl::queue& q = g->q;
    switch (T) {
        case 1: score_dec2_p<1>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 2: score_dec2_p<2>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 3: score_dec2_p<3>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 4: score_dec2_p<4>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 5: score_dec2_p<5>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 6: score_dec2_p<6>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 7: score_dec2_p<7>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        default: score_dec2_p<8>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
    }
    return 0;
    NS_CATCH
}

// The same scores once more, the keys read coalesced: ns_q4s_idx_score_dec2's lanes each read their own pool's row (256 B
// apart, 8 B a load), so a load of a sub-group touches 16 lines and the rows lean on the cache; here a work-group copies its
// 128 x P pools' next 32 inputs into local memory first (whole 64 B lines, 4 work-items a line), then each work-item takes
// its P pools' inputs from there. The sums as dec2's (each (row, pool, head) one work-item's, inputs in order): bit for bit.
}  // extern "C"

namespace q4s_i {
template <int TT, int P>
void score_dec3(sycl::queue& q, const float* qi, const half* pk, float* score, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, float scale) {
    constexpr int WG = 128, SGZ = 16, DC = 32, KW = DC / 2 + 1;   // inputs a step, words a staged pool row (padded)
    constexpr int NP = WG * P;                                   // pools a work-group
    const int64_t groups = (n + NP - 1) / NP;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(TT * H * D), h);
        sycl::local_accessor<uint32_t, 1> ks(sycl::range<1>(NP * KW), h);
        h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            const int lid = (int) it.get_local_id(0);
            for (int e = lid; e < TT * H * D; e += WG) qs[e] = qi[e];
            const int sg = lid / SGZ, lane = lid % SGZ;
            const int64_t g0 = it.get_group(0) * (int64_t) NP;
            const int64_t base = pp ? pp[0] : p0;
            const sycl::uint4* pk4 = reinterpret_cast<const sycl::uint4*>(pk);
            float acc[P][TT][H];
            for (int b = 0; b < P; ++b)
                for (int t = 0; t < TT; ++t)
                    for (int c = 0; c < H; ++c) acc[b][t][c] = 0.0f;
            for (int i0 = 0; i0 < D; i0 += DC) {
                sycl::group_barrier(it.get_group());
                // the step's inputs of the work-group's pools: 4 uint4 (64 B) a pool
                for (int u = lid; u < NP * 4; u += WG) {
                    const int pl = u / 4, q4 = u % 4;
                    const int64_t j = g0 + pl;
                    const sycl::uint4 v = j < n ? pk4[j * (D / 8) + i0 / 8 + q4] : sycl::uint4(0, 0, 0, 0);
                    uint32_t* dst = &ks[pl * KW + q4 * 4];
                    dst[0] = v.x();
                    dst[1] = v.y();
                    dst[2] = v.z();
                    dst[3] = v.w();
                }
                sycl::group_barrier(it.get_group());
                for (int e = 0; e < DC; e += 2) {
                    float kf[P][2];
                    for (int b = 0; b < P; ++b) {
                        const uint32_t w = ks[(sg * SGZ * P + b * SGZ + lane) * KW + e / 2];
                        const sycl::vec<half, 2> hv = sycl::bit_cast<sycl::vec<half, 2>>(w);
                        kf[b][0] = (float) hv[0];
                        kf[b][1] = (float) hv[1];
                    }
                    for (int e2 = 0; e2 < 2; ++e2)
                        for (int t = 0; t < TT; ++t)
                            for (int c = 0; c < H; ++c) {
                                const float qv = qs[(t * H + c) * D + i0 + e + e2];
                                for (int b = 0; b < P; ++b) acc[b][t][c] += qv * kf[b][e2];
                            }
                }
            }
            for (int b = 0; b < P; ++b) {
                const int64_t j = g0 + sg * SGZ * P + b * SGZ + lane;
                if (j >= n) continue;
                for (int t = 0; t < TT; ++t) {
                    const int64_t nv = (base + t + 1) / 4;
                    float s = NEG_INF;
                    if (j < nv) {
                        s = 0.0f;
                        for (int c = 0; c < H; ++c) s += acc[b][t][c] > 0.0f ? acc[b][t][c] : 0.0f;
                        s *= scale;
                    }
                    score[t * ld + j] = s;
                }
            }
        });
    });
}

template <int TT>
void score_dec3_p(sycl::queue& q, int64_t P, const float* qi, const half* pk, float* score, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, float scale) {
    if (P <= 0) P = TT <= 3 ? 4 : TT <= 5 ? 2 : 1;
    if (P >= 4 && TT <= 4) score_dec3<TT, 4>(q, qi, pk, score, n, ld, p0, pp, scale);
    else if (P >= 2) score_dec3<TT, 2>(q, qi, pk, score, n, ld, p0, pp, scale);
    else score_dec3<TT, 1>(q, qi, pk, score, n, ld, p0, pp, scale);
}
}  // namespace q4s_i

extern "C" {

int ns_q4s_idx_score_dec3(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t Hh,
                          int64_t Dd, float scale, int64_t P) {
    NS_TRY
    using namespace q4s_i;
    if (T <= 0 || n <= 0) return 0;
    if (T > 8 || !ns_q4s_idx_score_tiled_supported(Hh, Dd)) return ns_fail("ns_q4s_idx_score_dec3: at most 8 rows, 4 heads of 128");
    const half* pk = static_cast<const half*>(pooled);
    sycl::queue& q = g->q;
    switch (T) {
        case 1: score_dec3_p<1>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 2: score_dec3_p<2>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 3: score_dec3_p<3>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 4: score_dec3_p<4>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 5: score_dec3_p<5>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 6: score_dec3_p<6>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 7: score_dec3_p<7>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        default: score_dec3_p<8>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
    }
    return 0;
    NS_CATCH
}

// dec3 with the query values in registers: a lane holds input i0 + lane of each (row, head) and the products take it by a
// sub-group broadcast of a constant lane (a register region, no local-memory read). The sums as dec2's: bit for bit.
}  // extern "C"

namespace q4s_i {
template <int TT, int P>
void score_dec4(sycl::queue& q, const float* qi, const half* pk, float* score, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, float scale) {
    constexpr int WG = 128, SGZ = 16, DC = 32, KW = DC / 2 + 1;
    constexpr int NP = WG * P;
    const int64_t groups = (n + NP - 1) / NP;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> ks(sycl::range<1>(NP * KW), h);
        h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            auto sgp = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int sg = lid / SGZ, lane = lid % SGZ;
            const int64_t g0 = it.get_group(0) * (int64_t) NP;
            const int64_t base = pp ? pp[0] : p0;
            const sycl::uint4* pk4 = reinterpret_cast<const sycl::uint4*>(pk);
            float acc[P][TT][H];
            for (int b = 0; b < P; ++b)
                for (int t = 0; t < TT; ++t)
                    for (int c = 0; c < H; ++c) acc[b][t][c] = 0.0f;
            for (int i0 = 0; i0 < D; i0 += DC) {
                float qr[TT][H][DC / SGZ];
                for (int t = 0; t < TT; ++t)
                    for (int c = 0; c < H; ++c)
                        for (int u = 0; u < DC / SGZ; ++u) qr[t][c][u] = qi[(t * H + c) * D + i0 + u * SGZ + lane];
                sycl::group_barrier(it.get_group());
                for (int u = lid; u < NP * 4; u += WG) {
                    const int pl = u / 4, q4 = u % 4;
                    const int64_t j = g0 + pl;
                    const sycl::uint4 v = j < n ? pk4[j * (D / 8) + i0 / 8 + q4] : sycl::uint4(0, 0, 0, 0);
                    uint32_t* dst = &ks[pl * KW + q4 * 4];
                    dst[0] = v.x();
                    dst[1] = v.y();
                    dst[2] = v.z();
                    dst[3] = v.w();
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int e = 0; e < DC; e += 2) {
                    float kf[P][2];
                    for (int b = 0; b < P; ++b) {
                        const uint32_t w = ks[(sg * SGZ * P + b * SGZ + lane) * KW + e / 2];
                        const sycl::vec<half, 2> hv = sycl::bit_cast<sycl::vec<half, 2>>(w);
                        kf[b][0] = (float) hv[0];
                        kf[b][1] = (float) hv[1];
                    }
#pragma unroll
                    for (int e2 = 0; e2 < 2; ++e2)
                        for (int t = 0; t < TT; ++t)
                            for (int c = 0; c < H; ++c) {
                                const float qv = sycl::group_broadcast(sgp, qr[t][c][(e + e2) / SGZ], (e + e2) % SGZ);
                                for (int b = 0; b < P; ++b) acc[b][t][c] += qv * kf[b][e2];
                            }
                }
            }
            for (int b = 0; b < P; ++b) {
                const int64_t j = g0 + sg * SGZ * P + b * SGZ + lane;
                if (j >= n) continue;
                for (int t = 0; t < TT; ++t) {
                    const int64_t nv = (base + t + 1) / 4;
                    float s = NEG_INF;
                    if (j < nv) {
                        s = 0.0f;
                        for (int c = 0; c < H; ++c) s += acc[b][t][c] > 0.0f ? acc[b][t][c] : 0.0f;
                        s *= scale;
                    }
                    score[t * ld + j] = s;
                }
            }
        });
    });
}

template <int TT>
void score_dec4_p(sycl::queue& q, int64_t P, const float* qi, const half* pk, float* score, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, float scale) {
    // (B70 484K: P 1 the fastest at every row count - 1 row 0.064 ms a layer, 2 rows 0.072, 4 rows 0.084)
    if (P <= 0) P = 1;
    if (P >= 4 && TT <= 2) score_dec4<TT, 4>(q, qi, pk, score, n, ld, p0, pp, scale);
    else if (P >= 2 && TT <= 4) score_dec4<TT, 2>(q, qi, pk, score, n, ld, p0, pp, scale);
    else score_dec4<TT, 1>(q, qi, pk, score, n, ld, p0, pp, scale);
}
}  // namespace q4s_i

extern "C" {

int ns_q4s_idx_score_dec4(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t Hh,
                          int64_t Dd, float scale, int64_t P) {
    NS_TRY
    using namespace q4s_i;
    if (T <= 0 || n <= 0) return 0;
    if (T > 8 || !ns_q4s_idx_score_tiled_supported(Hh, Dd)) return ns_fail("ns_q4s_idx_score_dec4: at most 8 rows, 4 heads of 128");
    const half* pk = static_cast<const half*>(pooled);
    sycl::queue& q = g->q;
    switch (T) {
        case 1: score_dec4_p<1>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 2: score_dec4_p<2>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 3: score_dec4_p<3>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 4: score_dec4_p<4>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 5: score_dec4_p<5>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 6: score_dec4_p<6>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        case 7: score_dec4_p<7>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
        default: score_dec4_p<8>(q, P, qi, pk, score, n, ld, p0, pp, scale); break;
    }
    return 0;
    NS_CATCH
}

// The top K of each score row: glm.cpp's ns_topk's selection (every key above the K-th, then the first of the keys
// equal to it by position, all in ascending position order) found in fewer steps - three digits of 11 / 11 / 10 bits
// instead of four of 8, each digit's bin found by a work-group scan instead of one work-item walking 256 bins, and after
// the first digit the keys that share it (a few hundred to a few thousand of a long row) copied to local memory, so the
// last two digits read those instead of the row. The K-th key is the same whichever way it is found, so the selection
// is ns_topk's exactly.
int ns_q4s_topk(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K) {
    NS_TRY
    if (T <= 0) return 0;
    if (K <= 0 || K > n) return ns_fail("ns_q4s_topk: 0 < K <= n");
    constexpr int WG = 1024, NB = 2048, NH = 4, CAP = 8192, PER = NB / WG;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(NH * NB), h);
        sycl::local_accessor<uint32_t, 1> cand(sycl::range<1>(CAP), h);
        sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(8), h);   // prefix, mask, need, the bin's count, candidates
        h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = it.get_local_id(0);
            const float* row = score + r * ld;
            auto key = [](float f) {
                uint32_t u = sycl::bit_cast<uint32_t>(f);
                return (u & 0x80000000u) ? ~u : (u | 0x80000000u);   // larger float -> larger key
            };
            if (lid == 0) { st[0] = 0; st[1] = 0; st[2] = (uint32_t) K; st[4] = 0; }
            // one digit: the histogram of the keys under the prefix (from the row, or from the candidates), the bin where
            // the count of keys at or above it reaches `need`
            auto digit = [&](int shift, int bits, bool from_cand, uint32_t ncand) {
                const uint32_t nbin = 1u << bits, dmask = nbin - 1;
                for (int b = lid; b < NH * NB; b += WG) hist[b] = 0;
                sycl::group_barrier(it.get_group());
                const uint32_t prefix = st[0], mask = st[1];
                uint32_t* mine = &hist[(lid % NH) * NB];
                auto add = [&](uint32_t k) {
                    if ((k & mask) == prefix) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(mine[(k >> shift) & dmask]);
                        a.fetch_add(1u);
                    }
                };
                if (from_cand) {
                    for (uint32_t j = lid; j < ncand; j += WG) add(cand[j]);
                } else {
                    for (int64_t j = lid; j < n; j += WG) add(key(row[j]));
                }
                sycl::group_barrier(it.get_group());
                for (int b = lid; b < NB; b += WG) {
                    uint32_t c = 0;
                    for (int m = 0; m < NH; ++m) c += hist[m * NB + b];
                    hist[b] = c;
                }
                sycl::group_barrier(it.get_group());
                // the bins from the top: work-item i takes bins nbin - 1 - PER i .. (descending); the scan gives the count above them
                uint32_t cnt[PER], local = 0;
                for (int u = 0; u < PER; ++u) {
                    const int b = (int) nbin - 1 - PER * lid - u;
                    cnt[u] = b >= 0 ? hist[b] : 0u;
                    local += cnt[u];
                }
                const uint32_t need = st[2];
                uint32_t above = sycl::exclusive_scan_over_group(it.get_group(), local, sycl::plus<uint32_t>());
                if (above < need && above + local >= need) {
                    for (int u = 0; u < PER; ++u) {
                        const int b = (int) nbin - 1 - PER * lid - u;
                        if (above + cnt[u] >= need || b == 0) {
                            st[0] = prefix | ((uint32_t) b << shift);
                            st[1] = mask | (dmask << shift);
                            st[2] = need - above;
                            st[3] = cnt[u];
                            break;
                        }
                        above += cnt[u];
                    }
                }
                sycl::group_barrier(it.get_group());
            };
            sycl::group_barrier(it.get_group());
            digit(21, 11, false, 0);
            if (st[3] <= (uint32_t) CAP) {
                // the keys that share the first digit, to local memory (their order does not matter for the K-th key)
                const uint32_t prefix = st[0], mask = st[1];
                for (int64_t j = lid; j < n; j += WG) {
                    const uint32_t k = key(row[j]);
                    if ((k & mask) == prefix) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(st[4]);
                        cand[a.fetch_add(1u)] = k;
                    }
                }
                sycl::group_barrier(it.get_group());
                const uint32_t nc = st[4];
                digit(10, 11, true, nc);
                digit(0, 10, true, nc);
            } else {
                digit(10, 11, false, 0);
                digit(0, 10, false, 0);
            }
            // st[0] is the K-th key; every key above it goes, then the first st[2] equal ones by position (ns_topk's)
            const uint32_t kth = st[0], ties = st[2];
            const int64_t seg = (n + WG - 1) / WG, j0 = sycl::min<int64_t>(n, lid * seg), j1 = sycl::min<int64_t>(n, j0 + seg);
            uint32_t gt = 0, eq = 0;
            for (int64_t j = j0; j < j1; ++j) {
                const uint32_t k = key(row[j]);
                gt += k > kth;
                eq += k == kth;
            }
            const uint32_t eq_before = sycl::exclusive_scan_over_group(it.get_group(), eq, sycl::plus<uint32_t>());
            const uint32_t eq_take = eq_before >= ties ? 0u : sycl::min(eq, ties - eq_before);
            uint32_t at = sycl::exclusive_scan_over_group(it.get_group(), gt + eq_take, sycl::plus<uint32_t>());
            uint32_t eq_left = eq_take;
            for (int64_t j = j0; j < j1; ++j) {
                const uint32_t k = key(row[j]);
                if (k > kth || (k == kth && eq_left > 0)) {
                    if (k == kth) --eq_left;
                    sel[r * K + at++] = (int32_t) j;
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"

// The top K of a few rows (decode, verify: T <= 8) over many work-groups. ns_q4s_topk runs one work-group a row: at a
// long context (B70 224K: 56K pools) that work-group's four passes over the row took ~70 us a QSA layer. Here:
//   1. hist: the first digit's histogram (the key's top 11 bits) of each row, by many work-groups (global atomics);
//   2. split: every work-group finds the first digit's bin from it as ns_q4s_topk's scan does, then lists the keys of its
//      share of the row above that bin ("sure": fewer than K of them) and in it (the candidates, up to TKD_CAP; past that
//      the row is marked and done the old way below);
//   3. finish (a work-group a row): the last two digits over the candidates (ns_q4s_topk's code), the K-th key; the row's
//      selection - the sure ids, the candidates above the K-th key, the first `ties` equal ones by position - marked in a
//      bitmap of the row's positions (cleared by pass 1) and read out in ascending position order. The selection is
//      ns_q4s_topk's: the same set (fixed by the K-th key and the ties rule), the same order.
namespace q4s_tk {
constexpr int NB = 2048, CAP = 8192, EQ = 1024;
constexpr int HWG = 256;              // work-group of passes 1 and 2
constexpr int64_t SPAN = 8192;        // keys a work-group of passes 1 and 2
inline uint32_t key(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// the scratch, uint32: 8 heads of NB + 4 (a row's hist [NB], counts [4]: sure, candidates) at fixed places (kept zero
// between calls), then a body a row: sure [K], candidate keys [CAP], ids [CAP], the bitmap of the row's positions
constexpr int64_t HEAD = NB + 4, HEADS = 8 * HEAD;
inline int64_t body_words(int64_t K, int64_t n) { return K + 2 * CAP + (n + 31) / 32; }
}  // namespace q4s_tk

extern "C" {

size_t ns_q4s_topk_dec_scratch(int64_t T, int64_t K, int64_t n) {
    return (size_t) (q4s_tk::HEADS + T * q4s_tk::body_words(K, n)) * 4;
}

// kept: the scratch's histograms and counts are zero on entry (the caller's buffer kept between calls - zeroed once, then
// left zero by pass 3); else they are cleared first
int ns_q4s_topk_dec(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K, void* scratch, int64_t kept) {
    NS_TRY
    using namespace q4s_tk;
    if (T <= 0) return 0;
    if (K <= 0 || K > n || T > 8) return ns_fail("ns_q4s_topk_dec: 0 < K <= n, at most 8 rows");
    sycl::queue& q = g->q;
    uint32_t* scr = static_cast<uint32_t*>(scratch);
    const int64_t bw = body_words(K, n), bm0 = K + 2 * CAP;
    uint32_t* const bodies = scr + HEADS;
    if (!kept)
        q.fill(scr, 0u, (size_t) (T * HEAD));
    const int64_t nwg = (n + SPAN - 1) / SPAN;
    // 1. the first digit's histogram
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> lh(sycl::range<1>(NB), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) nwg * HWG), sycl::range<2>(1, HWG)), [=](sycl::nd_item<2> it) {
            const int64_t r = it.get_group(0), w = it.get_group(1);
            const int lid = (int) it.get_local_id(1);
            for (int b = lid; b < NB; b += HWG) lh[b] = 0;
            sycl::group_barrier(it.get_group());
            const float* row = score + r * ld;
            const int64_t a = w * SPAN, e = sycl::min<int64_t>(n, a + SPAN);
            // (the bitmap's words of this share cleared for pass 3; SPAN a multiple of 32)
            for (int64_t b = a / 32 + lid; b < (e + 31) / 32; b += HWG) bodies[r * bw + bm0 + b] = 0u;
            for (int64_t j = a + lid; j < e; j += HWG) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> x(lh[key(row[j]) >> 21]);
                x.fetch_add(1u);
            }
            sycl::group_barrier(it.get_group());
            uint32_t* gh = scr + r * HEAD;
            for (int b = lid; b < NB; b += HWG)
                if (lh[b]) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> x(gh[b]);
                    x.fetch_add(lh[b]);
                }
        });
    });
    // 2. the bin, then the sure keys and the candidates of each share
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) nwg * HWG), sycl::range<2>(1, HWG)), [=](sycl::nd_item<2> it) {
            constexpr int PER = NB / HWG;
            const int64_t r = it.get_group(0), w = it.get_group(1);
            const int lid = (int) it.get_local_id(1);
            uint32_t* base = scr + r * HEAD;
            const uint32_t* gh = base;
            uint32_t* cnt = base + NB;
            uint32_t cb[PER], local = 0;
            for (int u = 0; u < PER; ++u) {
                const int b = NB - 1 - PER * lid - u;
                cb[u] = gh[b];
                local += cb[u];
            }
            uint32_t above = sycl::exclusive_scan_over_group(it.get_group(), local, sycl::plus<uint32_t>());
            const uint32_t need = (uint32_t) K;
            if (above < need && above + local >= need) {
                for (int u = 0; u < PER; ++u) {
                    const int b = NB - 1 - PER * lid - u;
                    if (above + cb[u] >= need || b == 0) {
                        st[0] = (uint32_t) b;
                        break;
                    }
                    above += cb[u];
                }
            }
            sycl::group_barrier(it.get_group());
            const uint32_t b1 = st[0];
            const float* row = score + r * ld;
            uint32_t* sure = bodies + r * bw;
            uint32_t* ck = sure + K;
            uint32_t* ci = ck + CAP;
            const int64_t a = w * SPAN, e = sycl::min<int64_t>(n, a + SPAN);
            for (int64_t j = a + lid; j < e; j += HWG) {
                const uint32_t k = key(row[j]), d = k >> 21;
                if (d > b1) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> x(cnt[0]);
                    sure[x.fetch_add(1u)] = (uint32_t) j;
                } else if (d == b1) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> x(cnt[1]);
                    const uint32_t at = x.fetch_add(1u);
                    if (at < (uint32_t) CAP) {
                        ck[at] = k;
                        ci[at] = (uint32_t) j;
                    }
                }
            }
        });
    });
    // 3. the last two digits, the selection in position order
    q.submit([&](sycl::handler& h) {
        constexpr int WG = 1024, NH = 4, PER = NB / WG;
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(NH * NB), h);
        sycl::local_accessor<uint32_t, 1> cand(sycl::range<1>(CAP), h);
        sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* row = score + r * ld;
            uint32_t* base = scr + r * HEAD;
            const uint32_t* cnt = base + NB;
            const uint32_t* sure = bodies + r * bw;
            const uint32_t* ck = sure + K;
            const uint32_t* ci = ck + CAP;
            const uint32_t nsure = cnt[0], ncand = cnt[1];
            const bool over = ncand > (uint32_t) CAP;
            // ns_q4s_topk's digit (the same code)
            auto digit = [&](int shift, int bits, bool from_cand, uint32_t nc) {
                const uint32_t nbin = 1u << bits, dmask = nbin - 1;
                for (int b = lid; b < NH * NB; b += WG) hist[b] = 0;
                sycl::group_barrier(it.get_group());
                const uint32_t prefix = st[0], mask = st[1];
                uint32_t* mine = &hist[(lid % NH) * NB];
                auto add = [&](uint32_t k) {
                    if ((k & mask) == prefix) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(mine[(k >> shift) & dmask]);
                        a.fetch_add(1u);
                    }
                };
                if (from_cand) {
                    for (uint32_t j = lid; j < nc; j += WG) add(cand[j]);
                } else {
                    for (int64_t j = lid; j < n; j += WG) add(key(row[j]));
                }
                sycl::group_barrier(it.get_group());
                for (int b = lid; b < NB; b += WG) {
                    uint32_t c = 0;
                    for (int m = 0; m < NH; ++m) c += hist[m * NB + b];
                    hist[b] = c;
                }
                sycl::group_barrier(it.get_group());
                uint32_t cn[PER], local = 0;
                for (int u = 0; u < PER; ++u) {
                    const int b = (int) nbin - 1 - PER * lid - u;
                    cn[u] = b >= 0 ? hist[b] : 0u;
                    local += cn[u];
                }
                const uint32_t need = st[2];
                uint32_t above = sycl::exclusive_scan_over_group(it.get_group(), local, sycl::plus<uint32_t>());
                if (above < need && above + local >= need) {
                    for (int u = 0; u < PER; ++u) {
                        const int b = (int) nbin - 1 - PER * lid - u;
                        if (above + cn[u] >= need || b == 0) {
                            st[0] = prefix | ((uint32_t) b << shift);
                            st[1] = mask | (dmask << shift);
                            st[2] = need - above;
                            st[3] = cn[u];
                            break;
                        }
                        above += cn[u];
                    }
                }
                sycl::group_barrier(it.get_group());
            };
            if (lid == 0) { st[0] = 0; st[1] = 0; st[2] = (uint32_t) K; st[4] = 0; }
            sycl::group_barrier(it.get_group());
            if (over) {
                // (too many keys share the first digit: the row the old way)
                digit(21, 11, false, 0);
                digit(10, 11, false, 0);
                digit(0, 10, false, 0);
            } else {
                // the first digit as found by pass 2 (the same scan over the same histogram), then the candidates' digits
                {
                    const uint32_t* gh = base;
                    uint32_t cn[PER], local = 0;
                    for (int u = 0; u < PER; ++u) {
                        cn[u] = gh[NB - 1 - PER * lid - u];
                        local += cn[u];
                    }
                    uint32_t above = sycl::exclusive_scan_over_group(it.get_group(), local, sycl::plus<uint32_t>());
                    if (above < (uint32_t) K && above + local >= (uint32_t) K) {
                        for (int u = 0; u < PER; ++u) {
                            const int b = NB - 1 - PER * lid - u;
                            if (above + cn[u] >= (uint32_t) K || b == 0) {
                                st[0] = (uint32_t) b << 21;
                                st[1] = 0x7ffu << 21;
                                st[2] = (uint32_t) K - above;
                                break;
                            }
                            above += cn[u];
                        }
                    }
                }
                for (uint32_t j = lid; j < ncand; j += WG) cand[j] = ck[j];
                sycl::group_barrier(it.get_group());
                digit(10, 11, true, ncand);
                digit(0, 10, true, ncand);
            }
            const uint32_t kth = st[0], ties = st[2];
            // the selection: sure ids + candidates above kth marked in the bitmap; of the candidates equal to kth the first
            // `ties` by position (their rank among the equal ones)
            uint32_t neq = 0;
            if (!over) {
                for (uint32_t j = lid; j < ncand; j += WG) neq += ck[j] == kth;
                neq = sycl::reduce_over_group(it.get_group(), neq, sycl::plus<uint32_t>());
            }
            if (!over && neq <= (uint32_t) EQ) {
                uint32_t* bm = bodies + r * bw + bm0;
                uint32_t* eqs = &hist[0];   // [EQ] the equal candidates' positions
                if (lid == 0) st[5] = 0;
                sycl::group_barrier(it.get_group());
                auto mark = [&](uint32_t j) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group> m(bm[j / 32]);
                    m.fetch_or(1u << (j % 32));
                };
                for (uint32_t j = lid; j < nsure; j += WG) mark(sure[j]);
                for (uint32_t j = lid; j < ncand; j += WG) {
                    const uint32_t k = ck[j];
                    if (k > kth) mark(ci[j]);
                    else if (k == kth) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(st[5]);
                        eqs[a.fetch_add(1u)] = ci[j];
                    }
                }
                sycl::group_barrier(it.get_group());
                for (uint32_t i = lid; i < neq; i += WG) {
                    const uint32_t me = eqs[i];
                    uint32_t rank = 0;
                    for (uint32_t u = 0; u < neq; ++u) rank += eqs[u] < me;
                    if (rank < ties) mark(me);
                }
                sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
                // read out in position order: a work-item a run of words, the counts scanned
                const int64_t nw = (n + 31) / 32, per = (nw + WG - 1) / WG, w0 = sycl::min<int64_t>(nw, lid * per), w1 = sycl::min<int64_t>(nw, w0 + per);
                uint32_t c = 0;
                for (int64_t w = w0; w < w1; ++w) c += (uint32_t) sycl::popcount(bm[w]);
                uint32_t at = sycl::exclusive_scan_over_group(it.get_group(), c, sycl::plus<uint32_t>());
                for (int64_t w = w0; w < w1; ++w) {
                    uint32_t b = bm[w];
                    while (b) {
                        const int bit = sycl::ctz(b);
                        sel[r * K + at++] = (int32_t) (w * 32 + bit);
                        b &= b - 1;
                    }
                }
            } else {
                // (many equal keys, or the row done the old way: ns_q4s_topk's last pass over the row)
                const int64_t seg = (n + WG - 1) / WG, j0 = sycl::min<int64_t>(n, lid * seg), j1 = sycl::min<int64_t>(n, j0 + seg);
                uint32_t gt = 0, eq = 0;
                for (int64_t j = j0; j < j1; ++j) {
                    const uint32_t k = key(row[j]);
                    gt += k > kth;
                    eq += k == kth;
                }
                const uint32_t eq_before = sycl::exclusive_scan_over_group(it.get_group(), eq, sycl::plus<uint32_t>());
                const uint32_t eq_take = eq_before >= ties ? 0u : sycl::min(eq, ties - eq_before);
                uint32_t at = sycl::exclusive_scan_over_group(it.get_group(), gt + eq_take, sycl::plus<uint32_t>());
                uint32_t eq_left = eq_take;
                for (int64_t j = j0; j < j1; ++j) {
                    const uint32_t k = key(row[j]);
                    if (k > kth || (k == kth && eq_left > 0)) {
                        if (k == kth) --eq_left;
                        sel[r * K + at++] = (int32_t) j;
                    }
                }
            }
            // (the row's histogram and counts left zero for the next call)
            sycl::group_barrier(it.get_group());
            for (int b = lid; b < NB + 4; b += WG) base[b] = 0u;
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
