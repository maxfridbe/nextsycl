// pattn.cpp: the museglimmernvfp4 silo's prompt attention (mgn.h): the museglimmer silo's flash attention (silo.h ns_mg_attn_prompt,
// ns_mg_tq_attn_prompt) done another way, for passes of more than 32 rows. A segment of the keys and values is first unpacked - halves as
// they are cached, or TurboQuant codes times their scale - into the matrix unit's operand order in a work buffer small enough for the
// card's cache; then a thread takes 16 rows of one query head, a lane a row, holds their queries and their sums in registers and streams
// the tiles of 16 keys. The products are taken transposed, (K Q^T) and (V^T P^T), so that a row's scores lie in its own lane: the running
// softmax has no step across lanes, and P is already the operand the second product wants. No local memory, no barriers. Nothing here knows
// NVFP4: with the products in int8 the attention is what a long prompt waits for.
#include "xmx.hpp"

namespace mgn {
constexpr int AD = 128, KT = 16, TV = KT * AD;   // features of a head, keys a tile, halves of a tile (4 KB)
constexpr int AR = 16;                           // rows a thread
constexpr float NEG = -1e30f;

// keys (or values) at positions [j0, j0 + n) (n a multiple of 16) of each key head -> tiles [head][n / 16][TV], each a run of A operands
// ([8][16] half): keys [8 blocks of 16 features][2][8 keys][16 features], values [16][8 features][16 keys]; positions outside [lo, hi) zeros.
// Half caches [Hkv][cap][128], or (cb: the role's centroids) TurboQuant rows of 128 codes of 8 bits and a float32 scale
void unpack(sycl::queue& q, const void* cache, const float* cb, bool values, int64_t Hkv, int64_t cap, int64_t j0, int64_t n, int64_t lo, int64_t hi, half* out) {
    constexpr int SG = 32, QT = AD / SG;
    q.parallel_for(sycl::nd_range<1>((size_t) (Hkv * n * QT * SG), SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int64_t i = (int64_t) it.get_group(0), h = i / (n * QT), k = i / QT % n, j = j0 + k;
        const int d = (int) (i % QT) * SG + (int) it.get_local_id(0), kn = (int) (k % KT);
        half v = 0.0f;
        if (j >= lo && j < hi) {
            const int64_t sl = h * cap + j % cap;
            if (cb) {
                const uint8_t* row = static_cast<const uint8_t*>(cache) + sl * (AD + 4);
                v = (half) (*reinterpret_cast<const float*>(row + AD) * cb[row[d]]);
            } else {
                v = static_cast<const half*>(cache)[sl * AD + d];
            }
        }
        const int at = values ? d / 8 * 128 + d % 8 * 16 + kn : (d / 16 * 2 + kn / 8) * 128 + kn % 8 * 16 + d % 16;
        out[(h * (n / KT) + k / KT) * TV + at] = v;
    });
}

struct PaArgs {
    const float* q;     // [T][Hq][128]
    const half* k;      // tiles of the segment, [Hkv][nt][TV]
    const half* v;
    float* st;          // the rows' sums between segments [T][Hq][128 + 2]
    float* out;         // [T][Hq][128]
    int64_t p0, win, t0;   // t0: the segment's first tile (a position / 16)
    int T, Hq, per_kv, nt;
    bool first, last;
};

void pattn_launch(sycl::queue& queue, const PaArgs a) {
    using namespace mgnx;
    using F8 = sycl::vec<float, 8>;
    // a work-group: the query heads of a key head x 2 blocks of rows, reading the same tiles
    const int rbs = (a.T + AR - 1) / AR, RB = 2, wg = a.per_kv * RB, kvs = a.Hq / a.per_kv;
    mgnx::launch(queue, (size_t) ((rbs + RB - 1) / RB * kvs * wg), (size_t) wg, [=](sycl::nd_item<1> it) {
        auto sg = it.get_sub_group();
        const int g = (int) it.get_group(0), l = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int kv = g % kvs, rb = g / kvs * RB + l / a.per_kv, h = kv * a.per_kv + l % a.per_kv;
        if (rb >= rbs) return;
        const int r0 = rb * AR, nr = a.T - r0 < AR ? a.T - r0 : AR;
        const bool mine = lane < nr;   // (the last block's lanes past the rows: zeros, not written)
        // the block's keys: from its first row's first to its last row's own
        const int64_t jlo = a.win > 0 && a.p0 + r0 - a.win + 1 > 0 ? a.p0 + r0 - a.win + 1 : 0, jhi = a.p0 + r0 + nr;
        const int64_t t_lo = jlo / KT > a.t0 ? jlo / KT : a.t0, t_hi = (jhi + KT - 1) / KT < a.t0 + a.nt ? (jhi + KT - 1) / KT : a.t0 + a.nt;
        // tiles before which some row's keys have not begun, past which some row's end
        const int64_t full_lo = a.win > 0 && a.p0 + r0 + nr > a.win ? (a.p0 + r0 + nr - a.win + KT - 1) / KT : 0, full_hi = (a.p0 + r0 + 1) / KT;
        // the row's query x log2(e) / sqrt(128) as half, a B operand a block of 16 features (its pairs); its sums, 8 features each
        constexpr float QS = 0.08838834764831845f * 1.4426950408889634f;
        const float* qp = a.q + (int64_t(r0 + (mine ? lane : 0)) * a.Hq + h) * AD;
        float* st = a.st ? a.st + (int64_t(r0 + (mine ? lane : 0)) * a.Hq + h) * (AD + 2) : nullptr;
        i8v qb[8];
        f8v o[16];
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const F8 x0 = *reinterpret_cast<const F8*>(qp + 16 * f), x1 = *reinterpret_cast<const F8*>(qp + 16 * f + 8);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float u = p < 4 ? x0[2 * p % 8] : x1[2 * p % 8], v = p < 4 ? x0[2 * p % 8 + 1] : x1[2 * p % 8 + 1];
                qb[f][p] = mine ? (int) ((uint32_t) sycl::bit_cast<uint16_t>((half) (u * QS)) | (uint32_t) sycl::bit_cast<uint16_t>((half) (v * QS)) << 16) : 0;
            }
        }
        float mx = NEG, sum = 0.0f;
        if (a.first) {
#pragma unroll
            for (int f = 0; f < 16; ++f) o[f] = f8v{};
        } else {
#pragma unroll
            for (int f = 0; f < 16; ++f) {
                const F8 x = *reinterpret_cast<const F8*>(st + 8 * f);
#pragma unroll
                for (int m = 0; m < 8; ++m) o[f][m] = x[m];
            }
            mx = st[AD];
            sum = st[AD + 1];
        }
        const half* kt = a.k + (int64_t(kv) * a.nt - a.t0) * TV;
        const half* vt = a.v + (int64_t(kv) * a.nt - a.t0) * TV;
        for (int64_t t = t_lo; t < t_hi; ++t) {
            // the work-group's first 8 threads ask for the tiles PF ahead, 1 KB each
            constexpr int PF = 3;
            if (l < 8 && t + PF < t_hi) ahead((l < 4 ? kt : vt) + (t + PF) * TV + (l % 4) * 512, lane);
            // the row's scores of the tile's 16 keys
            f8v s0 = {}, s1 = {};
#pragma unroll
            for (int f = 0; f < 8; ++f) {
                s0 = mad16(load_a(kt + t * TV + f * 256), qb[f], s0);
                s1 = mad16(load_a(kt + t * TV + f * 256 + 128), qb[f], s1);
            }
            if (t < full_lo || t >= full_hi) {
                // the row's keys: its position's and before it, within the window
                const int j = (int) (t * KT - a.p0) - r0 - lane;   // the tile's first key less the row's position
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    s0[m] = (j + m > 0) | ((a.win > 0) & (j + m <= -(int) a.win)) ? NEG * 4.0f : s0[m];
                    s1[m] = (j + m + 8 > 0) | ((a.win > 0) & (j + m + 8 <= -(int) a.win)) ? NEG * 4.0f : s1[m];
                }
            }
            float m1 = mx;
#pragma unroll
            for (int m = 0; m < 8; ++m) m1 = sycl::fmax(m1, sycl::fmax((float) s0[m], (float) s1[m]));
            // (exp2 of what lies far below: 0)
            const float c = sycl::native::exp2(mx - m1);
            float part = 0.0f;
            i8v pb;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float e0 = sycl::native::exp2(s0[2 * m] - m1), e1 = sycl::native::exp2(s0[2 * m + 1] - m1);
                const float e2 = sycl::native::exp2(s1[2 * m] - m1), e3 = sycl::native::exp2(s1[2 * m + 1] - m1);
                part += (e0 + e1) + (e2 + e3);
                pb[m] = (int) ((uint32_t) sycl::bit_cast<uint16_t>((half) e0) | (uint32_t) sycl::bit_cast<uint16_t>((half) e1) << 16);
                pb[m + 4] = (int) ((uint32_t) sycl::bit_cast<uint16_t>((half) e2) | (uint32_t) sycl::bit_cast<uint16_t>((half) e3) << 16);
            }
            sum = sum * c + part;
            if (sycl::any_of_group(sg, m1 != mx)) {
#pragma unroll
                for (int f = 0; f < 16; ++f)
#pragma unroll
                    for (int m = 0; m < 8; ++m) o[f][m] *= c;
            }
            mx = m1;
#pragma unroll
            for (int f = 0; f < 16; ++f) o[f] = mad16(load_a(vt + t * TV + f * 128), pb, o[f]);
        }
        if (!mine) return;
        if (!a.last) {
#pragma unroll
            for (int f = 0; f < 16; ++f) *reinterpret_cast<F8*>(st + 8 * f) = F8(o[f][0], o[f][1], o[f][2], o[f][3], o[f][4], o[f][5], o[f][6], o[f][7]);
            st[AD] = mx;
            st[AD + 1] = sum;
            return;
        }
        float* op = a.out + (int64_t(r0 + lane) * a.Hq + h) * AD;
        const float inv = 1.0f / sycl::fmax(sum, 1e-30f);
#pragma unroll
        for (int f = 0; f < 16; ++f)
            *reinterpret_cast<F8*>(op + 8 * f) = F8(o[f][0], o[f][1], o[f][2], o[f][3], o[f][4], o[f][5], o[f][6], o[f][7]) * inv;
    });
}

// the keys of a segment (a multiple of 16)
constexpr int64_t SEG = 16384;
inline int64_t align64(int64_t n) { return (n + 63) / 64 * 64; }
struct Plan {
    int64_t lo, hi, t0, tiles, seg;   // the pass's keys, their first tile and tiles, the tiles a segment
};
inline Plan plan_of(int64_t T, int64_t p0, int64_t win) {
    const int64_t lo = win > 0 && p0 - win + 1 > 0 ? p0 - win + 1 : 0, hi = p0 + T, t0 = lo / KT, tiles = (hi + KT - 1) / KT - t0;
    return {lo, hi, t0, tiles, tiles < SEG / KT ? tiles : SEG / KT};
}
}  // namespace mgn

extern "C" {

int ns_mgn_pattn_supported(int64_t T, int64_t Hq, int64_t Hkv, int64_t D) {
    return T > MGN_FEW && D == mgn::AD && Hkv > 0 && Hq % Hkv == 0 && Hq / Hkv <= 16 ? 1 : 0;
}

int64_t ns_mgn_pattn_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t p0, int64_t win) {
    const mgn::Plan p = mgn::plan_of(T, p0, win);
    const int64_t st = p.seg < p.tiles ? (T + mgn::AR - 1) / mgn::AR * Hq * mgn::AR * (mgn::AD + 2) * 4 : 0;
    return 2 * Hkv * p.seg * mgn::TV * 2 + mgn::align64(st);
}

int ns_mgn_pattn(ns_gpu* g, const float* q, const void* kc, const void* vc, const float* kcb, const float* vcb, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap,
                 int64_t p0, int64_t win, float* out, void* scratch) {
    NS_TRY
    using namespace mgn;
    if (!ns_mgn_pattn_supported(T, Hq, Hkv, AD) || (kcb == nullptr) != (vcb == nullptr)) return ns_fail("ns_mgn_pattn: a shape it does not take");
    const Plan p = plan_of(T, p0, win);
    if (p.hi - p.lo > cap) return ns_fail("ns_mgn_pattn: more keys than the cache's slots");
    half* k = static_cast<half*>(scratch);
    half* v = k + Hkv * p.seg * TV;
    float* st = p.seg < p.tiles ? reinterpret_cast<float*>(v + Hkv * p.seg * TV) : nullptr;
    for (int64_t at = 0; at < p.tiles; at += p.seg) {
        const int64_t nt = p.tiles - at < p.seg ? p.tiles - at : p.seg, j0 = (p.t0 + at) * KT;
        unpack(g->q, kc, kcb, false, Hkv, cap, j0, nt * KT, p.lo, p.hi, k);
        unpack(g->q, vc, vcb, true, Hkv, cap, j0, nt * KT, p.lo, p.hi, v);
        pattn_launch(g->q, PaArgs{q, k, v, st, out, p0, win, p.t0 + at, (int) T, (int) Hq, (int) (Hq / Hkv), (int) nt, at == 0, at + nt >= p.tiles});
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
