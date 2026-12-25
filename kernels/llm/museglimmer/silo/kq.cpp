// kq.cpp: the museglimmer silo (silo.h) - Muse Glimmer's K-quant matrices (Q4_K, Q6_K: the Q4_K_M and Q6_K files)
// repacked at load, losslessly, a row at a time, and their decode products on XMX. A repacked row, by groups of 64 (two
// blocks of 32):
//   its 4-bit parts [n_in / 2]: a group's 32 bytes, byte i element i's low 4 bits | element 32 + i's << 4 (Q4_K's own
//     order) - a dword of them masked is 4 consecutive elements of the first block, shifted the second's;
//   Q6_K: its high 2 bits [n_in / 4]: a group's 4 dwords, dword p's byte q element 8p + q's of the first block in bits
//     0-1, of the second in 2-3, element 8p + 4 + q's in 4-5 and 6-7 - each a mask and a shift from its 4-bit parts;
//   its 256-blocks' scales: Q4_K d, dmin, then the 8 scales and the 8 minimums unpacked from their 6 bits (20 bytes);
//     Q6_K its 16 int8 scales and d (18 bytes); padded to 16 bytes.
// Rows are 16-byte aligned, so a matrix's rows r0.. are a view of it.
//
// The product: the weights are the B operand (int8 DPAS 8 x 32 x 16): a lane a row of a 16-row tile, its group's 32
// bytes (and 16 of high bits) expanded by masks and shifts into dwords, written to local memory in the packed layout;
// the decode rows the A operand (8 tokens a tile, xq.hpp's token-major quants). The int32 sums land a row a lane, so
// its scales are the lane's own: x its d sc and the token's scale, less its dmin m x the token's block sum (Q4_K); Q6_K's
// scales are a 16's: a block is two tiles, the other half zero. A token's arithmetic is the same however many tokens a
// pass has (a verify row's sums its one-row pass's).
//
// That product (kmmvq) is now the reference; the default (kfrag, 2026-12-25) does the same arithmetic without the trip
// through local memory: a lane's row's group, already in its registers, is the DPAS's B operand as it stands (the packed
// layout holds a column's 32 values as 8 dwords - the lane's own), fed to the instruction by its built-in (dpas.hpp), the
// tokens' quants block reads; tiles of 1, 2, 4 or 8 tokens. The same groups a sub-group in the same order, the same float
// steps, the same sum of the sub-groups' parts: every output bit for bit kmmvq's at every count of tokens (`llm kernels`
// checks 1..32). On the B70 (INT4 gate 19968 x 6656, GB/s of weights): one token 481 -> 523-561, 16 tokens 402 -> 434-453,
// 32 tokens 233 -> 339-350.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "xq.hpp"
#include "dpas.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdlib>
#include <string>

namespace {
using half = sycl::half;
namespace jm = sycl::ext::oneapi::experimental::matrix;
constexpr int SG = 16;
constexpr int Q4K = 12, Q6K = 14;

inline int64_t pad16(int64_t n) { return (n + 15) / 16 * 16; }
inline int64_t aux_at(int ty, int64_t n) { return ty == Q4K ? n / 2 : n / 2 + n / 4; }
inline int64_t aux_blk(int ty) { return ty == Q4K ? 20 : 18; }
inline int64_t row_bytes(int ty, int64_t n) { return aux_at(ty, n) + pad16(n / 256 * aux_blk(ty)); }

template <typename T>
inline auto gpm(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto lpm(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

// Q4_K's 6-bit scale and minimum j (0..7) of a block's 12 bytes (ggml's get_scale_min_k4)
inline void scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// a Q6_K dword's 4 bytes of 6 bits less 32, as int8 (no borrow between the bytes)
inline uint32_t less32(uint32_t v) { return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }

// RT tiles (16 RT rows) a sub-group, SK sub-groups a work-group splitting the groups (KG consecutive ones a step: their
// loads issued first), TT tiles of 8 tokens; NG groups of 16 tokens (a draft tree's 17..32: the second group's
// activations gs bytes on), each work-group one group's, the NG work-groups of a block of rows next to each other in
// the launch - they run together, so the rows' weights come from memory once and from L2 for the other (a token's
// arithmetic unchanged: its group's work-group is the 16-token pass's)
template <int TY, int RT, int SK, int TT, int KG, int NG = 1>
void kmmvq(sycl::queue& q, const uint8_t* w, const int8_t* xa0, const float* xs0, const float* xm0, float* y0, int64_t n_in, int64_t n_out, int64_t ncols0,
           int64_t gs = 0) {
    // TT 4 (32 tokens in one work-group): tiles 2 and 3 are the second group's (gs bytes on), the weights unpacked once
    constexpr int NTOK = TT > 2 ? TT * 8 : 16;
    const int64_t ng = n_in / 64;
    const int64_t rb = row_bytes(TY, n_in), aux = aux_at(TY, n_in);
    constexpr int ROWS = RT * 16;
    // its B tiles a group (512 bytes, 128 dwords each): Q4_K a block's; Q6_K a block's halves
    constexpr int NT = TY == Q4K ? 2 : 4;
    // Q4_K's tiles in two sets taken in turn (one barrier a step); Q6_K's, twice the size, in one (local memory bounds
    // the work-groups a core holds)
    constexpr int NS = TY == Q4K ? 2 : 1;
    const int64_t groups = (n_out + ROWS - 1) / ROWS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(SK > 1 ? SK * RT * NTOK * 16 : 1), h);
        sycl::local_accessor<uint32_t, 1> tiles(sycl::range<1>(SK * NS * NT * 128), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) groups * NG * SK * SG), sycl::range<1>(SK * SG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            // this work-group's rows and token group (its tokens, the output's columns from 16 gsel on)
            const int64_t gsel = (int64_t) it.get_group(0) % NG, row0 = ((int64_t) it.get_group(0) / NG) * ROWS;
            const int8_t* xa = xa0 + gsel * gs;
            const float* xs = (const float*) ((const uint8_t*) xs0 + gsel * gs);
            const float* xm = (const float*) ((const uint8_t*) xm0 + gsel * gs);
            float* y = y0 + gsel * 16 * n_out;
            const int64_t ncols = NG > 1 ? sycl::min<int64_t>(16, ncols0 - gsel * 16) : ncols0;
            uint32_t* tl0 = tiles.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * NS * NT * 128;
            int par = 0;
            // the products' sums, and (Q4_K) the minimums' apart (a group of 16 tokens each)
            float acc[1][RT][TT][8], accm[1][RT][TT][8];
#pragma unroll
            for (int gi = 0; gi < 1; ++gi)
#pragma unroll
            for (int t = 0; t < RT; ++t)
#pragma unroll
                for (int u = 0; u < TT; ++u)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[gi][t][u][e] = accm[gi][t][u][e] = 0.0f;
            for (int64_t g0 = (int64_t) sgi * KG; g0 < ng; g0 += SK * KG) {
              // the step's weights: KG groups of each tile's rows (a lane its row's)
              sycl::vec<uint32_t, 4> wn[KG][RT][2], wh[KG][RT];
#pragma unroll
              for (int kg = 0; kg < KG; ++kg)
#pragma unroll
                for (int t = 0; t < RT; ++t) {
                    const int64_t g = sycl::min(g0 + kg, ng - 1);
                    const int64_t row = row0 + t * 16 + lane;
                    const uint8_t* wr = w + (row < n_out ? row : n_out - 1) * rb;
                    wn[kg][t][0] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + g * 32);
                    wn[kg][t][1] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + g * 32 + 16);
                    if constexpr (TY == Q6K) wh[kg][t] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + n_in / 2 + g * 16);
                }
#pragma unroll
              for (int kg = 0; kg < KG; ++kg) {
                const int64_t g = g0 + kg;
                if (g >= ng) break;
                const int64_t k0 = 2 * g, blk = g / 4, j = g % 4;
                // the tokens' quants of the group's two blocks, their scales (and block sums)
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> am[2][TT];
#pragma unroll
                for (int b = 0; b < 2; ++b)
#pragma unroll
                    for (int u = 0; u < TT; ++u) jm::joint_matrix_load(sg, am[b][u], gpm(xa + (u / 2) * gs + (k0 + b) * 512 + (u % 2) * 256), (size_t) 32);
                // (8 tokens' each a load: [block][16 tokens])
                sycl::vec<float, 8> ts[2][TT], tm[2][TT];
#pragma unroll
                for (int b = 0; b < 2; ++b)
#pragma unroll
                    for (int u = 0; u < TT; ++u) {
                        const float* xsu = (const float*) ((const uint8_t*) xs + (u / 2) * gs);
                        const float* xmu = (const float*) ((const uint8_t*) xm + (u / 2) * gs);
                        ts[b][u] = *reinterpret_cast<const sycl::vec<float, 8>*>(xsu + (k0 + b) * 16 + (u % 2) * 8);
                        if constexpr (TY == Q4K) tm[b][u] = *reinterpret_cast<const sycl::vec<float, 8>*>(xmu + (k0 + b) * 16 + (u % 2) * 8);
                    }
#pragma unroll
                for (int t = 0; t < RT; ++t) {
                    // two sets of tiles in turn, a set rewritten only after the barrier past its reads; one set: past
                    // its last reads
                    uint32_t* tl = tl0 + par * NT * 128;
                    if constexpr (NS == 2) par ^= 1;
                    else sycl::group_barrier(sg);
                    const int64_t row = row0 + t * 16 + lane;
                    const uint8_t* wr = w + (row < n_out ? row : n_out - 1) * rb;
                    const sycl::vec<uint32_t, 4> n0 = wn[kg][t][0], n1 = wn[kg][t][1];
                    uint32_t nd[8] = {n0[0], n0[1], n0[2], n0[3], n1[0], n1[1], n1[2], n1[3]};
                    // its scales: the lane's own row's
                    float sl[4], ml[2] = {0.0f, 0.0f};
                    if constexpr (TY == Q4K) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            tl[i * 16 + lane] = nd[i] & 0x0F0F0F0Fu;
                            tl[128 + i * 16 + lane] = (nd[i] >> 4) & 0x0F0F0F0Fu;
                        }
                        const uint8_t* a = wr + aux + blk * 20;
                        const float d = (float) *reinterpret_cast<const half*>(a), dm = (float) *reinterpret_cast<const half*>(a + 2);
                        sl[0] = d * (float) a[4 + 2 * j];
                        sl[1] = d * (float) a[4 + 2 * j + 1];
                        ml[0] = dm * (float) a[12 + 2 * j];
                        ml[1] = dm * (float) a[12 + 2 * j + 1];
                    } else {
                        const sycl::vec<uint32_t, 4> hv = wh[kg][t];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t hp = hv[i / 2];
                            const uint32_t h0 = (i % 2 == 0 ? hp << 4 : hp) & 0x30303030u;
                            const uint32_t h1 = (i % 2 == 0 ? hp << 2 : hp >> 2) & 0x30303030u;
                            const uint32_t v0 = less32((nd[i] & 0x0F0F0F0Fu) | h0), v1 = less32(((nd[i] >> 4) & 0x0F0F0F0Fu) | h1);
                            // tile 2 b + half: block b's dwords of that half (K 16 half ..), the other half zero
                            const bool lo = i < 4;
                            tl[0 * 128 + i * 16 + lane] = lo ? v0 : 0u;
                            tl[1 * 128 + i * 16 + lane] = lo ? 0u : v0;
                            tl[2 * 128 + i * 16 + lane] = lo ? v1 : 0u;
                            tl[3 * 128 + i * 16 + lane] = lo ? 0u : v1;
                        }
                        const uint8_t* a = wr + aux + blk * 18;
                        const float d = (float) *reinterpret_cast<const half*>(a + 16);
#pragma unroll
                        for (int u = 0; u < 4; ++u) sl[u] = d * (float) (int8_t) a[4 * j + u];
                    }
                    sycl::group_barrier(sg);
                    // a group's tokens against the unpacked tiles: its A tiles, scales and sums given (a macro: the
                    // accumulators stay in registers - a lambda taking them by reference put them in memory, 57 GB/s)
#define NS_MG_KQ_MADS(AMG, TSG, TMG, GI) \
                    for (int bt = 0; bt < NT; ++bt) {                                                                                                        \
                        const int b = TY == Q4K ? bt : bt / 2;                                                                                               \
                        jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> bm;                                      \
                        jm::joint_matrix_load(sg, bm, lpm(reinterpret_cast<int8_t*>(tl + bt * 128)), (size_t) 64);                                           \
                        _Pragma("unroll") for (int u = 0; u < TT; ++u) {                                                                                     \
                            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> cm;                                                      \
                            jm::joint_matrix_fill(sg, cm, 0);                                                                                                \
                            jm::joint_matrix_mad(sg, cm, AMG[b][u], bm, cm);                                                                                 \
                            int e = 0;                                                                                                                       \
                            if constexpr (TY == Q4K) {                                                                                                       \
                                const float s = sl[b];                                                                                                       \
                                jm::joint_matrix_apply(sg, cm, [&](int32_t& v) {                                                                             \
                                    acc[GI][t][u][e] = sycl::fma((float) v, s * TSG[b][u][e], acc[GI][t][u][e]);                                             \
                                    ++e;                                                                                                                     \
                                });                                                                                                                          \
                                _Pragma("unroll") for (int e2 = 0; e2 < 8; ++e2) accm[GI][t][u][e2] = sycl::fma(ml[b], TMG[b][u][e2], accm[GI][t][u][e2]);   \
                            } else {                                                                                                                         \
                                const float s = sl[bt];                                                                                                      \
                                jm::joint_matrix_apply(sg, cm, [&](int32_t& v) {                                                                             \
                                    acc[GI][t][u][e] = sycl::fma((float) v, s * TSG[b][u][e], acc[GI][t][u][e]);                                             \
                                    ++e;                                                                                                                     \
                                });                                                                                                                          \
                            }                                                                                                                                \
                        }                                                                                                                                    \
                    }
#pragma unroll
                    NS_MG_KQ_MADS(am, ts, tm, 0)
#undef NS_MG_KQ_MADS
                }
              }
            }
            // element e of tile u: token 8u + e (of the group), the lane's row
            if constexpr (SK == 1) {
#pragma unroll
                for (int gi = 0; gi < 1; ++gi)
#pragma unroll
                for (int t = 0; t < RT; ++t) {
                    const int64_t row = row0 + t * 16 + lane;
                    if (row >= n_out) continue;
#pragma unroll
                    for (int u = 0; u < TT; ++u)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            if (gi * 16 + u * 8 + e < ncols) y[(gi * 16 + u * 8 + e) * n_out + row] = acc[gi][t][u][e] - accm[gi][t][u][e];
                }
            } else {
                float* rd = red.get_multi_ptr<sycl::access::decorated::no>().get();
#pragma unroll
                for (int gi = 0; gi < 1; ++gi)
#pragma unroll
                for (int t = 0; t < RT; ++t)
#pragma unroll
                    for (int u = 0; u < TT; ++u)
#pragma unroll
                        for (int e = 0; e < 8; ++e) rd[((sgi * RT + t) * NTOK + gi * 16 + u * 8 + e) * 16 + lane] = acc[gi][t][u][e] - accm[gi][t][u][e];
                sycl::group_barrier(it.get_group());
                for (int i = (int) it.get_local_id(0); i < RT * NTOK * 16; i += SK * SG) {
                    const int ln = i % 16, tk = (i / 16) % NTOK, t = i / (16 * NTOK);
                    const int64_t row = row0 + t * 16 + ln;
                    if (tk >= ncols || row >= n_out) continue;
                    float v = 0.0f;
                    for (int s2 = 0; s2 < SK; ++s2) v += rd[((s2 * RT + t) * NTOK + tk) * 16 + ln];
                    y[tk * n_out + row] = v;
                }
            }
        });
    });
}

template <int TY, int TT, int NG = 1>
void kmmvq_shape(int shape, sycl::queue& q, const uint8_t* w, const int8_t* xa, const float* xs, const float* xm, float* y, int64_t n_in, int64_t n_out, int64_t ncols,
                 int64_t gs = 0) {
    // by default a work-group's sub-groups split the row's groups evenly, 2 a step: 16, 13 (Muse's 6656 and 19968: 104
    // and 312 groups) or 8 of them
    if (shape == 0) {
        const int64_t ng = n_in / 64;
        shape = ng % 32 == 0 ? 5 : ng % 26 == 0 ? 6 : ng % 16 == 0 ? 1 : 5;
    }
    switch (shape) {
        case 1: kmmvq<TY, 1, 8, TT, 2, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
        case 2: kmmvq<TY, 1, 4, TT, 2, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
        case 3: kmmvq<TY, 1, 8, TT, 4, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
        case 4: kmmvq<TY, 2, 8, TT, 2, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
        case 6: kmmvq<TY, 1, 13, TT, 2, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
        case 7: kmmvq<TY, 1, 13, TT, 4, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
        default: kmmvq<TY, 1, 16, TT, 2, NG>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
    }
}

// The products with each lane's row decoded in its registers (dpas.hpp, NS_MG_KQ_FRAG, the default): kmmvq's rows, its
// groups a sub-group in its order (SK sub-groups split a row's groups, KG consecutive ones a step), its float steps and its
// sum of the sub-groups' parts - a token's result is kmmvq's bit for bit, at any count of tokens - but a lane's 64 values
// go from its registers straight to the DPAS (no tile in local memory, no barrier). A pass's tokens are NT tiles, the
// last of MR rows (1, 2, 4 or 8: a shorter instruction and fewer steps for a pass of fewer tokens), the others of 8 (tile
// u's tokens 8u.., from the activations' group u / 2). A work-group takes RTW sets of SK sub-groups, each set 16 rows (the
// sets read the same quants of the tokens, the later ones from the cache). NG 2: as kmmvq's NG (two work-groups a block
// of rows, each one group of 16 tokens).
template <int TY, int SK, int KG, int NT, int MR, int NG = 1, int RTW = 1>
void kfrag(sycl::queue& q, const uint8_t* w, const int8_t* xa0, const float* xs0, const float* xm0, float* y0, int64_t n_in, int64_t n_out, int64_t ncols0,
           int64_t gs = 0) {
    constexpr int NTOK = (NT - 1) * 8 + MR;
    // the last tile
    constexpr int UL = NT - 1;
    constexpr int ROWS = 16 * RTW;
    const int64_t ng = n_in / 64;
    const int64_t rb = row_bytes(TY, n_in), aux = aux_at(TY, n_in);
    // B operands a group: Q4_K its two blocks; Q6_K their halves (the other half zero, as kmmvq's tiles)
    constexpr int NBO = TY == Q4K ? 2 : 4;
    const int64_t groups = (n_out + ROWS - 1) / ROWS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(SK > 1 ? RTW * SK * NTOK * 16 : 1), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) groups * NG * RTW * SK * SG), sycl::range<1>(RTW * SK * SG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sga = (int) sg.get_group_linear_id();
            // this sub-group's set (its 16 rows) and its place in the set (its groups)
            const int set = sga / SK, sgi = sga % SK;
            const int64_t gsel = (int64_t) it.get_group(0) % NG, row0 = ((int64_t) it.get_group(0) / NG) * ROWS + set * 16;
            const int8_t* xa = xa0 + gsel * gs;
            const float* xs = (const float*) ((const uint8_t*) xs0 + gsel * gs);
            const float* xm = (const float*) ((const uint8_t*) xm0 + gsel * gs);
            float* y = y0 + gsel * 16 * n_out;
            const int64_t ncols = NG > 1 ? sycl::min<int64_t>(16, ncols0 - gsel * 16) : ncols0;
            const int64_t row = row0 + lane;
            const uint8_t* wr = w + (row < n_out ? row : n_out - 1) * rb;
            float acc[NT][8], accm[NT][8];
#pragma unroll
            for (int u = 0; u < NT; ++u)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[u][e] = accm[u][e] = 0.0f;
            for (int64_t g0 = (int64_t) sgi * KG; g0 < ng; g0 += SK * KG) {
                // the step's weights: KG groups of the lane's row (past the row's end its last group again)
                sycl::vec<uint32_t, 4> wn[KG][2], wh[KG];
#pragma unroll
                for (int kg = 0; kg < KG; ++kg) {
                    const int64_t g = sycl::min(g0 + kg, ng - 1);
                    wn[kg][0] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + g * 32);
                    wn[kg][1] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + g * 32 + 16);
                    if constexpr (TY == Q6K) wh[kg] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + n_in / 2 + g * 16);
                }
#pragma unroll
                for (int kg = 0; kg < KG; ++kg) {
                    const int64_t g = g0 + kg;
                    if (g >= ng) break;
                    const int64_t k0 = 2 * g, blk = g / 4, j = g % 4;
                    const sycl::vec<uint32_t, 4> n0 = wn[kg][0], n1 = wn[kg][1];
                    const uint32_t nd[8] = {n0[0], n0[1], n0[2], n0[3], n1[0], n1[1], n1[2], n1[3]};
                    // the row's scales and its B operands (kmmvq's tiles, in registers)
                    float sl[4], ml[2] = {0.0f, 0.0f};
                    mgdp::i8v bo[NBO];
                    if constexpr (TY == Q4K) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            bo[0][i] = (int) (nd[i] & 0x0F0F0F0Fu);
                            bo[1][i] = (int) ((nd[i] >> 4) & 0x0F0F0F0Fu);
                        }
                        const uint8_t* a = wr + aux + blk * 20;
                        const float d = (float) *reinterpret_cast<const half*>(a), dm = (float) *reinterpret_cast<const half*>(a + 2);
                        sl[0] = d * (float) a[4 + 2 * j];
                        sl[1] = d * (float) a[4 + 2 * j + 1];
                        ml[0] = dm * (float) a[12 + 2 * j];
                        ml[1] = dm * (float) a[12 + 2 * j + 1];
                    } else {
                        const sycl::vec<uint32_t, 4> hv = wh[kg];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t hp = hv[i / 2];
                            const uint32_t h0 = (i % 2 == 0 ? hp << 4 : hp) & 0x30303030u;
                            const uint32_t h1 = (i % 2 == 0 ? hp << 2 : hp >> 2) & 0x30303030u;
                            const uint32_t v0 = less32((nd[i] & 0x0F0F0F0Fu) | h0), v1 = less32(((nd[i] >> 4) & 0x0F0F0F0Fu) | h1);
                            const bool lo = i < 4;
                            bo[0][i] = (int) (lo ? v0 : 0u);
                            bo[1][i] = (int) (lo ? 0u : v0);
                            bo[2][i] = (int) (lo ? v1 : 0u);
                            bo[3][i] = (int) (lo ? 0u : v1);
                        }
                        const uint8_t* a = wr + aux + blk * 18;
                        const float d = (float) *reinterpret_cast<const half*>(a + 16);
#pragma unroll
                        for (int u = 0; u < 4; ++u) sl[u] = d * (float) (int8_t) a[4 * j + u];
                    }
// tile U's (R rows) product CM of block k0 + b into its sums (a macro: the sums stay in registers)
#define NS_MG_KF_EPI(U, R, CM)                                                                                         \
    {                                                                                                                  \
        const float* tsu = (const float*) ((const uint8_t*) xs + ((U) / 2) * gs) + (k0 + b) * 16 + ((U) % 2) * 8;     \
        _Pragma("unroll") for (int e = 0; e < (R); ++e) acc[U][e] = sycl::fma((float) mgdp::el(CM, e), s * tsu[e], acc[U][e]); \
        if constexpr (TY == Q4K) {                                                                                     \
            const float* tmu = (const float*) ((const uint8_t*) xm + ((U) / 2) * gs) + (k0 + b) * 16 + ((U) % 2) * 8; \
            _Pragma("unroll") for (int e = 0; e < (R); ++e) accm[U][e] = sycl::fma(ml[b], tmu[e], accm[U][e]);        \
        }                                                                                                              \
    }
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        // the tokens' quants of block k0 + b (8 tokens' 32 bytes each, 256 bytes a tile): the full tiles, the last
                        typename mgdp::Op<8>::a am[NT > 1 ? NT - 1 : 1];
#pragma unroll
                        for (int u = 0; u < NT - 1; ++u) am[u] = mgdp::load_a<8>(xa + (u / 2) * gs + (k0 + b) * 512 + (u % 2) * 256, lane);
                        const typename mgdp::Op<MR>::a al = mgdp::load_a<MR>(xa + (UL / 2) * gs + (k0 + b) * 512 + (UL % 2) * 256, lane);
#pragma unroll
                        for (int hh = 0; hh < NBO / 2; ++hh) {
                            const int bt = b * (NBO / 2) + hh;
                            const float s = TY == Q4K ? sl[b] : sl[bt];
#pragma unroll
                            for (int u = 0; u < NT - 1; ++u) {
                                const auto cm = mgdp::mad<8>(am[u], bo[bt]);
                                NS_MG_KF_EPI(u, 8, cm)
                            }
                            const auto cl = mgdp::mad<MR>(al, bo[bt]);
                            NS_MG_KF_EPI(UL, MR, cl)
                        }
                    }
#undef NS_MG_KF_EPI
                }
            }
            // token 8u + e of the set, the lane's row: the sub-groups' parts added in kmmvq's order
            if constexpr (SK == 1) {
                if (row < n_out) {
#pragma unroll
                    for (int u = 0; u < NT; ++u)
#pragma unroll
                        for (int e = 0; e < (u == UL ? MR : 8); ++e)
                            if (u * 8 + e < ncols) y[(u * 8 + e) * n_out + row] = acc[u][e] - accm[u][e];
                }
            } else {
                float* rd = red.get_multi_ptr<sycl::access::decorated::no>().get() + set * SK * NTOK * 16;
#pragma unroll
                for (int u = 0; u < NT; ++u)
#pragma unroll
                    for (int e = 0; e < (u == UL ? MR : 8); ++e) rd[(sgi * NTOK + u * 8 + e) * 16 + lane] = acc[u][e] - accm[u][e];
                sycl::group_barrier(it.get_group());
                for (int i = sgi * SG + lane; i < NTOK * 16; i += SK * SG) {
                    const int ln = i % 16, tk = i / 16;
                    const int64_t r = row0 + ln;
                    if (tk >= ncols || r >= n_out) continue;
                    float v = 0.0f;
                    for (int s2 = 0; s2 < SK; ++s2) v += rd[(s2 * NTOK + tk) * 16 + ln];
                    y[tk * n_out + r] = v;
                }
            }
        });
    });
}

// kfrag at a pass's token count: ceil(n / 8) tiles, the last of 1, 2, 4 or 8 rows (n's remainder rounded up)
template <int TY, int SK, int RTW>
void kfrag_n(sycl::queue& q, const uint8_t* w, const int8_t* xa, const float* xs, const float* xm, float* y, int64_t n_in, int64_t n_out, int64_t ncols, int64_t gs) {
    const int nt = (int) ((ncols + 7) / 8), rem = (int) (ncols - 8 * (nt - 1));
    const int mr = rem <= 1 ? 1 : rem <= 2 ? 2 : rem <= 4 ? 4 : 8;
#define NS_MG_KF_CASE(NT_, MR_) \
    case NT_ * 16 + MR_: kfrag<TY, SK, 2, NT_, MR_, 1, RTW>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs); break;
    switch (nt * 16 + mr) {
        NS_MG_KF_CASE(1, 1) NS_MG_KF_CASE(1, 2) NS_MG_KF_CASE(1, 4) NS_MG_KF_CASE(1, 8)
        NS_MG_KF_CASE(2, 1) NS_MG_KF_CASE(2, 2) NS_MG_KF_CASE(2, 4) NS_MG_KF_CASE(2, 8)
        NS_MG_KF_CASE(3, 1) NS_MG_KF_CASE(3, 2) NS_MG_KF_CASE(3, 4) NS_MG_KF_CASE(3, 8)
        NS_MG_KF_CASE(4, 1) NS_MG_KF_CASE(4, 2) NS_MG_KF_CASE(4, 4) NS_MG_KF_CASE(4, 8)
        default: break;
    }
#undef NS_MG_KF_CASE
}

// kfrag for a pass (a set's sub-groups and groups a step as kmmvq_shape's: 16, 13 or 8 sub-groups, 2 groups a step). `v`
// (NS_MG_KQ_FRAG): 2 (default) two sets a work-group from 2 tokens on (the B70, INT4 gate 19968 x 6656: 16 tokens 434 GB/s
// against 419 for one set, 32 tokens 339 against 323); 1 one set
template <int TY, int SK>
void kfrag_cols(int v, sycl::queue& q, const uint8_t* w, const int8_t* xa, const float* xs, const float* xm, float* y, int64_t n_in, int64_t n_out, int64_t ncols,
                int64_t gs, bool wide_ng) {
    if (wide_ng && ncols > 16) kfrag<TY, SK, 2, 2, 8, 2>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs);
    else if (ncols == 1 || v < 2 || SK == 8) kfrag_n<TY, SK, 1>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs);
    else if constexpr (SK != 8) kfrag_n<TY, SK, 2>(q, w, xa, xs, xm, y, n_in, n_out, ncols, gs);
}

template <int TY>
bool kfrag_shape(int v, int shape, sycl::queue& q, const uint8_t* w, const int8_t* xa, const float* xs, const float* xm, float* y, int64_t n_in, int64_t n_out,
                 int64_t ncols, int64_t gs, bool wide_ng) {
    if (shape == 0) {
        const int64_t ng = n_in / 64;
        shape = ng % 32 == 0 ? 5 : ng % 26 == 0 ? 6 : ng % 16 == 0 ? 1 : 5;
    }
    switch (shape) {
        case 1: kfrag_cols<TY, 8>(v, q, w, xa, xs, xm, y, n_in, n_out, ncols, gs, wide_ng); return true;
        case 5: kfrag_cols<TY, 16>(v, q, w, xa, xs, xm, y, n_in, n_out, ncols, gs, wide_ng); return true;
        case 6: kfrag_cols<TY, 13>(v, q, w, xa, xs, xm, y, n_in, n_out, ncols, gs, wide_ng); return true;
        default: return false;
    }
}

}  // namespace

extern "C" {

int ns_mg_kr_supported(int type, int64_t n_in) { return (type == Q4K || type == Q6K) && n_in % 256 == 0; }
size_t ns_mg_kr_row_bytes(int type, int64_t n_in) { return (size_t) row_bytes(type, n_in); }

int ns_mg_kr_pack(ns_gpu* g, int type, const void* raw, int64_t rows, int64_t n_in, void* dst) {
    NS_TRY
    if (!ns_mg_kr_supported(type, n_in)) return ns_fail("ns_mg_kr_pack: Q4_K or Q6_K, n_in a multiple of 256");
    const uint8_t* src = (const uint8_t*) raw;
    uint8_t* o = (uint8_t*) dst;
    const int64_t nbr = n_in / 256, rb = row_bytes(type, n_in), aux = aux_at(type, n_in);
    // a work-item a 256-block
    if (type == Q4K) {
        g->q.parallel_for(sycl::range<1>((size_t) (rows * nbr)), [=](sycl::id<1> id) {
            const int64_t row = id[0] / nbr, b = id[0] % nbr;
            const uint8_t* s = src + (row * nbr + b) * 144;
            uint8_t* orow = o + row * rb;
            for (int i = 0; i < 128; ++i) orow[b * 128 + i] = s[16 + i];
            uint8_t* a = orow + aux + b * 20;
            for (int i = 0; i < 4; ++i) a[i] = s[i];
            for (int jj = 0; jj < 8; ++jj) {
                int sc, m;
                scale_min(jj, s + 4, sc, m);
                a[4 + jj] = (uint8_t) sc;
                a[12 + jj] = (uint8_t) m;
            }
        });
    } else {
        g->q.parallel_for(sycl::range<1>((size_t) (rows * nbr)), [=](sycl::id<1> id) {
            const int64_t row = id[0] / nbr, b = id[0] % nbr;
            const uint8_t* s = src + (row * nbr + b) * 210;
            const uint8_t *ql = s, *qh = s + 128;
            uint8_t qv[256];
            // ggml's dequantize_row_q6_K order: element e's 6 bits (before the -32)
            for (int n = 0; n < 2; ++n)
                for (int l = 0; l < 32; ++l) {
                    const uint8_t* L = ql + 64 * n;
                    const uint8_t H = qh[32 * n + l];
                    qv[128 * n + l] = (uint8_t) ((L[l] & 0xF) | ((H & 3) << 4));
                    qv[128 * n + l + 32] = (uint8_t) ((L[l + 32] & 0xF) | (((H >> 2) & 3) << 4));
                    qv[128 * n + l + 64] = (uint8_t) ((L[l] >> 4) | (((H >> 4) & 3) << 4));
                    qv[128 * n + l + 96] = (uint8_t) ((L[l + 32] >> 4) | (((H >> 6) & 3) << 4));
                }
            uint8_t* orow = o + row * rb;
            for (int jj = 0; jj < 4; ++jj) {
                const uint8_t* q = qv + 64 * jj;
                const int64_t gi = b * 4 + jj;
                for (int i = 0; i < 32; ++i) orow[gi * 32 + i] = (uint8_t) ((q[i] & 15) | ((q[32 + i] & 15) << 4));
                // dword p byte qq: element 8p + qq (bits 0-1: the first block's, 2-3 the second's), 8p + 4 + qq (4-7)
                for (int p = 0; p < 4; ++p)
                    for (int qq = 0; qq < 4; ++qq) {
                        const int e0 = 8 * p + qq, e1 = 8 * p + 4 + qq;
                        orow[n_in / 2 + gi * 16 + p * 4 + qq] =
                            (uint8_t) ((q[e0] >> 4) | ((q[32 + e0] >> 4) << 2) | ((q[e1] >> 4) << 4) | ((q[32 + e1] >> 4) << 6));
                    }
            }
            for (int i = 0; i < 18; ++i) orow[aux + b * 18 + i] = s[192 + i];
        });
    }
    return 0;
    NS_CATCH
}

// NS_MG_KQ_FRAG: 0 kmmvq for every pass (the weights through a tile in local memory; the same sums); 1, 2 kfrag with one
// or two sets of sub-groups a work-group (kfrag_cols)
static const int fragv = [] { const char* v = std::getenv("NS_MG_KQ_FRAG"); return v ? std::atoi(v) : 2; }();

// frag: the register-decoded products (kfrag) where they take the shape, else kmmvq (the reference)
static int kr_mmvq(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols, bool frag) {
    if (ncols < 1 || ncols > mgxq::MAXCOLS || !ns_mg_kr_supported(type, n_in) || n_out % 16 != 0)
        return ns_fail("ns_mg_kr_mmvq: Q4_K or Q6_K, 1..32 columns, n_in a multiple of 256, n_out of 16");
    // more than 16 columns (a draft tree's): kfrag one work-group the 32 tokens (the weights read and decoded once;
    // NS_MG_WIDE=interleave: two work-groups a block of rows, each its 16); kmmvq default (interleave) one launch whose
    // neighbouring work-groups take the two groups of 16 (the weights read once, unpacked twice: 32 columns ~235 GB/s of
    // weights on the B70 against ~400 for 16); NS_MG_WIDE=split two products of 16 (read and unpacked twice: ~210); tt4
    // one work-group the 32 tokens (four tiles of 8: unpacked once, but ~47 GB/s - its accumulators leave the registers)
    static const int wide = [] {
        const char* v = std::getenv("NS_MG_WIDE");
        return !v ? 3 : std::string(v) == "split" ? 1 : std::string(v) == "tt4" ? 0 : std::string(v) == "interleave" ? 2 : 3;
    }();
    const bool split = wide == 1;
    if (ncols > mgxq::XCOLS && split) {
        // a group of 16 columns at a time (each column's arithmetic its own: the same sums)
        for (int64_t g0 = 0; g0 < ncols; g0 += mgxq::XCOLS) {
            const int r = kr_mmvq(g, type, w, (const uint8_t*) xq + (size_t) (g0 / mgxq::XCOLS) * mgxq::bytes(n_in), y + g0 * n_out, n_in, n_out,
                                  ncols - g0 < mgxq::XCOLS ? ncols - g0 : mgxq::XCOLS, frag);
            if (r) return r;
        }
        return 0;
    }
    const int8_t* xa = (const int8_t*) xq + mgxq::rowq(n_in);
    const float* xs = (const float*) ((const uint8_t*) xq + mgxq::scales(n_in));
    const float* xm = (const float*) ((const uint8_t*) xq + mgxq::sums(n_in));
    // NS_MG_KQ_SHAPE: tiles a sub-group, sub-groups a work-group, groups a step (0: by the width; 1: 1, 8, 2; 2: 1, 4, 2;
    // 3: 1, 8, 4; 4: 2, 8, 2; 5: 1, 16, 2; 6: 1, 13, 2; 7: 1, 13, 4)
    static const int shape = [] { const char* v = std::getenv("NS_MG_KQ_SHAPE"); return v ? std::atoi(v) : 0; }();
    const uint8_t* wb = (const uint8_t*) w;
    const int64_t gs = (int64_t) mgxq::bytes(n_in);
    // NS_MG_KQ_REF_K: Q4_K rows of at least this many inputs keep kmmvq up to 16 tokens (the B70: the INT4 ffn_down, 19968
    // inputs, reads 470 GB/s there against kfrag's 451 at one token, 401 against 375 at 16; kfrag past 16; Q6_K's down is
    // kfrag's at every width); 0: kfrag for every matrix
    static const int64_t ref_k = [] { const char* v = std::getenv("NS_MG_KQ_REF_K"); return v ? std::atoll(v) : (int64_t) 16384; }();
    if (frag && type == Q4K && ref_k > 0 && n_in >= ref_k && ncols <= mgxq::XCOLS) frag = false;
    if (frag) {
        const bool ng2 = wide == 2;
        if (type == Q4K ? kfrag_shape<Q4K>(fragv, shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols, gs, ng2)
                        : kfrag_shape<Q6K>(fragv, shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols, gs, ng2))
            return 0;
    }
    if (type == Q4K) {
        if (ncols <= 8) kmmvq_shape<Q4K, 1>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols);
        else if (ncols <= 16) kmmvq_shape<Q4K, 2>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols);
        else if (wide != 0) kmmvq_shape<Q4K, 2, 2>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols, gs);
        else kmmvq_shape<Q4K, 4>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols, gs);
    } else {
        if (ncols <= 8) kmmvq_shape<Q6K, 1>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols);
        else if (ncols <= 16) kmmvq_shape<Q6K, 2>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols);
        else if (wide != 0) kmmvq_shape<Q6K, 2, 2>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols, gs);
        else kmmvq_shape<Q6K, 4>(shape, g->q, wb, xa, xs, xm, y, n_in, n_out, ncols, gs);
    }
    return 0;
}

int ns_mg_kr_mmvq(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols) {
    NS_TRY
    return kr_mmvq(g, type, w, xq, y, n_in, n_out, ncols, fragv > 0);
    NS_CATCH
}

int ns_mg_kr_mmvq_ref(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols) {
    NS_TRY
    return kr_mmvq(g, type, w, xq, y, n_in, n_out, ncols, false);
    NS_CATCH
}

int ns_mg_kr_f16(ns_gpu* g, int type, const void* w, int64_t rows, int64_t n_in, uint16_t* dst) {
    NS_TRY
    if (!ns_mg_kr_supported(type, n_in)) return ns_fail("ns_mg_kr_f16: Q4_K or Q6_K, n_in a multiple of 256");
    const uint8_t* wb = (const uint8_t*) w;
    half* o = (half*) dst;
    const int64_t nc = n_in / 16, rb = row_bytes(type, n_in), aux = aux_at(type, n_in);
    // a work-item 16 consecutive outputs (one scale: block b's half h of group gi), consecutive ones a row's next
    if (type == Q4K) {
        g->q.parallel_for(sycl::range<1>((size_t) (rows * nc)), [=](sycl::id<1> id) {
            const int64_t row = id[0] / nc, c = id[0] % nc, gi = c / 4, q = c % 4, b = q / 2, hh = q % 2, blk = gi / 4, j = gi % 4;
            const uint8_t* wr = wb + row * rb;
            const uint8_t* a = wr + aux + blk * 20;
            const float d = (float) *reinterpret_cast<const half*>(a), dm = (float) *reinterpret_cast<const half*>(a + 2);
            const float sc = d * (float) a[4 + 2 * j + b], mn = dm * (float) a[12 + 2 * j + b];
            const sycl::vec<uint8_t, 16> v = *reinterpret_cast<const sycl::vec<uint8_t, 16>*>(wr + gi * 32 + hh * 16);
            sycl::vec<half, 16> out;
#pragma unroll
            for (int i = 0; i < 16; ++i) out[i] = (half) (sc * (float) (b ? v[i] >> 4 : v[i] & 15) - mn);
            *reinterpret_cast<sycl::vec<half, 16>*>(o + row * n_in + c * 16) = out;
        });
    } else {
        g->q.parallel_for(sycl::range<1>((size_t) (rows * nc)), [=](sycl::id<1> id) {
            const int64_t row = id[0] / nc, c = id[0] % nc, gi = c / 4, q = c % 4, b = q / 2, hh = q % 2, blk = gi / 4, j = gi % 4;
            const uint8_t* wr = wb + row * rb;
            const uint8_t* a = wr + aux + blk * 18;
            const float sc = (float) *reinterpret_cast<const half*>(a + 16) * (float) (int8_t) a[4 * j + 2 * b + hh];
            const sycl::vec<uint8_t, 16> v = *reinterpret_cast<const sycl::vec<uint8_t, 16>*>(wr + gi * 32 + hh * 16);
            // its high bits: dwords 2 hh, 2 hh + 1 of the group's 4 (elements 16 hh ..)
            const sycl::vec<uint8_t, 8> hv = *reinterpret_cast<const sycl::vec<uint8_t, 8>*>(wr + n_in / 2 + gi * 16 + hh * 8);
            sycl::vec<half, 16> out;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int dw = i / 4, qq = i % 4;   // dword 4 hh + dw of the K order
                const int hb = (hv[(dw / 2) * 4 + qq] >> ((b ? 2 : 0) + (dw % 2 ? 4 : 0))) & 3;
                const int qv = (int) ((b ? v[i] >> 4 : v[i] & 15) | (hb << 4)) - 32;
                out[i] = (half) (sc * (float) qv);
            }
            *reinterpret_cast<sycl::vec<half, 16>*>(o + row * n_in + c * 16) = out;
        });
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
