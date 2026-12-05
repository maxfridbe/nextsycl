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
