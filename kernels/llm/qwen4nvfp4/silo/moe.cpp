// moe.cpp: the qwen4nvfp4 silo's routed experts for a few rows (decode and verify passes; q4n.h): the scale folded into the
// code in registers (exact in half), the matrix unit adding straight across the 16-value groups, the expert's float32 scale
// once at the end. An expert that several rows of a verify pass picked is read once: its slots are the systolic rows of
// one DPAS, and a slot's sums are the bits it has alone. Gate, up and the SwiGLU between them are one launch.
#include "q4n.hpp"

namespace q4n {
constexpr int UN = 8;        // slots an entry
constexpr int UE = 2 + UN;   // ints an entry

// acc [RC][16] += a step x the rows at `xa` (float32 or half), inputs [k, k + 64)
template <int FORM, int RC, typename XT>
Q4N_FN void rows_step(Step<FORM>& s, const V<uint64_t, RC>& xa, int k, V<float, 16 * RC>& acc) {
    V<half, 64 * RC> xh;
#pragma unroll
    for (int r = 0; r < RC; ++r) {
        const uint64_t p = xa[r];
        V<XT, 64> f = es::block_load<XT, 64>(reinterpret_cast<const XT*>(p) + k, A4);
        xh.template select<64, 1>(64 * r) = V<half, 64>(f);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        V<half, 256> b = s.tile(q);
        V<half, 16 * RC> a;
#pragma unroll
        for (int r = 0; r < RC; ++r) a.template select<16, 1>(16 * r) = xh.template select<16, 1>(64 * r + 16 * q);
        acc = xmx::dpas<8, RC, float, float, half, half>(acc, b, a);
    }
}
template <int FORM, int RC, typename XT>
Q4N_FN void rows_stream(const uint8_t* w, const V<uint64_t, RC>& xa, int k0, int k1, V<float, 16 * RC>& acc) {
    constexpr int B = Step<FORM>::BYTES;
    Step<FORM> s0, s1;
    s0.load(w + int64_t(k0 / STEP) * B);
    for (int k = k0; k < k1; k += 2 * STEP) {
        const bool two = k + STEP < k1;
        if (two) s1.load(w + int64_t(k / STEP + 1) * B);
        rows_step<FORM, RC, XT>(s0, xa, k, acc);
        if (k + 2 * STEP < k1) s0.load(w + int64_t(k / STEP + 2) * B);
        if (two) rows_step<FORM, RC, XT>(s1, xa, k + STEP, acc);
    }
}

struct ExArgs {
    const uint8_t* base;
    int64_t stride, off;
    const float* tails;
    const int32_t* ids;
    const int32_t* uni;
    const float* x;
    int64_t xdiv;
    half* h;
    float* ys;
    int n, ff, K;
};

// entry u: its expert, its slots (an entry past the table's count: none)
struct Entry {
    int e, n;
    const int32_t* sl;
    int u;
    Q4N_FN int slot(int r) const { return sl ? sl[r < n ? r : 0] : u; }
};
Q4N_FN Entry entry_of(const ExArgs& a, int u) {
    if (!a.uni) return Entry{a.ids[u], 1, nullptr, u};
    if (u >= a.uni[0]) return Entry{0, 0, nullptr, u};
    const int32_t* en = a.uni + 1 + u * UE;
    return Entry{en[0], en[1], en + 2, u};
}

// gate and up of an entry's 16 outputs: four threads (gate / up x two halves of the inputs)
template <int FORM, int RC>
Q4N_FN void gu_part(const ExArgs& a, const Entry& en, int g, int p) {
    const uint8_t* w = a.base + en.e * a.stride + ((p & 2) ? a.off : 0) + g * group_bytes(FORM, a.n);
    V<uint64_t, RC> xa;
#pragma unroll
    for (int r = 0; r < RC; ++r) xa[r] = reinterpret_cast<uint64_t>(a.x + int64_t(en.slot(r) / a.xdiv) * a.n);
    V<float, 16 * RC> acc = 0.0f;
    const int hk = a.n / 2;
    rows_stream<FORM, RC, float>(w, xa, (p & 1) * hk, ((p & 1) + 1) * hk, acc);
    es::slm_block_store<float, 16 * RC>((uint32_t) (p * UN * 64), acc);
}

template <int FORM, bool ONE>
void gu_launch(sycl::queue& q, const ExArgs a) {
    const int groups = a.ff / GR;
    launch<128>(q, (size_t) a.K * groups * 4, 4, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        es::slm_init<4 * UN * 64>();
        const int at = (int) it.get_group(0), p = (int) it.get_local_id(0);
        const int g = at % groups;
        const Entry en = entry_of(a, at / groups);
        if (en.n == 0) return;
        if constexpr (ONE) {
            gu_part<FORM, 1>(a, en, g, p);
        } else {
            if (en.n == 1) gu_part<FORM, 1>(a, en, g, p);
            else if (en.n == 2) gu_part<FORM, 2>(a, en, g, p);
            else if (en.n <= 4) gu_part<FORM, 4>(a, en, g, p);
            else gu_part<FORM, 8>(a, en, g, p);
        }
        es::barrier();
        const float sg = a.tails[4 * en.e] * post_of(FORM), su = a.tails[4 * en.e + 1] * post_of(FORM);
        for (int r = p; r < en.n; r += 4) {
            auto part = [&](int i) SYCL_ESIMD_FUNCTION { return es::slm_block_load<float, 16>((uint32_t) (i * UN * 64 + r * 64)); };
            V<float, 16> gv = part(0) + part(1), uv = part(2) + part(3);
            gv = gv * sg;
            uv = uv * su;
            V<float, 16> v = gv * sigmoid_v<16>(gv) * uv;
            es::block_store<half, 16>(a.h + int64_t(en.slot(r)) * a.ff + g * GR, V<half, 16>(v), A4);
        }
    });
}

template <int FORM, int RC>
Q4N_FN void down_part(const ExArgs& a, const Entry& en, int g) {
    const uint8_t* w = a.base + en.e * a.stride + a.off + g * group_bytes(FORM, a.ff);
    V<uint64_t, RC> xa;
#pragma unroll
    for (int r = 0; r < RC; ++r) xa[r] = reinterpret_cast<uint64_t>(a.h + int64_t(en.slot(r)) * a.ff);
    V<float, 16 * RC> acc = 0.0f;
    rows_stream<FORM, RC, half>(w, xa, 0, a.ff, acc);
    const float sd = a.tails[4 * en.e + 2] * post_of(FORM);
#pragma unroll
    for (int r = 0; r < RC; ++r) {
        if (r >= en.n) break;
        V<float, 16> v = acc.template select<16, 1>(16 * r);
        es::block_store<float, 16>(a.ys + int64_t(en.slot(r)) * a.n + g * GR, V<float, 16>(v * sd), A4);
    }
}

template <int FORM, bool ONE>
void down_launch(sycl::queue& q, const ExArgs a) {
    const int groups = a.n / GR;
    launch<128>(q, (size_t) a.K * groups, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int at = (int) it.get_group(0), g = at % groups;
        const Entry en = entry_of(a, at / groups);
        if (en.n == 0) return;
        if constexpr (ONE) {
            down_part<FORM, 1>(a, en, g);
        } else {
            if (en.n == 1) down_part<FORM, 1>(a, en, g);
            else if (en.n == 2) down_part<FORM, 2>(a, en, g);
            else if (en.n <= 4) down_part<FORM, 4>(a, en, g);
            else down_part<FORM, 8>(a, en, g);
        }
    });
}
constexpr int MAXK = 256;
}  // namespace q4n

extern "C" {

// the slots of each distinct expert in entries of at most 8, by expert: 16 threads of 16 experts each compare the ids, the
// entries before a thread's from the counts the others left in local memory
int ns_q4n_experts_index(ns_gpu* g, const int32_t* ids, int64_t K, int32_t* uni) {
    NS_TRY
    using namespace q4n;
    if (K < 1 || K > MAXK) return ns_fail("ns_q4n_experts_index: 1..256 slots");
    const int k_ = (int) K;
    launch<128>(g->q, 16, 16, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        es::slm_init<64>();
        const int th = (int) it.get_local_id(0), blocks = (k_ + 15) / 16;
        // a bit a slot, 16 slots a word, for each of this thread's experts
        V<uint16_t, 256> hit = (uint16_t) 0;   // [16 blocks][16 experts]
        for (int b = 0; b < blocks; ++b) {
            V<int32_t, 16> id = -1;
            const int n = k_ - 16 * b;
            if (n >= 16) id = es::block_load<int32_t, 16>(ids + 16 * b, A4);
            else for (int i = 0; i < n; i += 8) id.template select<8, 1>(i) = es::block_load<int32_t, 8>(ids + 16 * b + i, A4);
#pragma unroll
            for (int e = 0; e < 16; ++e) hit[16 * b + e] = es::pack_mask(id == th * 16 + e);
        }
        V<uint32_t, 16> count = 0u;
        for (int b = 0; b < blocks; ++b) {
            V<uint32_t, 16> w = hit.template select<16, 1>(16 * b);
            count += es::cbit(w);
        }
        V<uint32_t, 16> entries = (count + (uint32_t) (UN - 1)) / (uint32_t) UN;
        const uint32_t mine = es::reduce<uint32_t>(entries, std::plus<>());
        es::slm_scalar_store<uint32_t>((uint32_t) (4 * th), mine);
        es::barrier();
        V<uint32_t, 16> all = es::slm_block_load<uint32_t, 16>(0);
        int u = 0, total = 0;
        for (int i = 0; i < 16; ++i) {
            const int c = (int) (uint32_t) all[i];
            if (i < th) u += c;
            total += c;
        }
        for (int e = 0; e < 16; ++e) {
            int left = (int) (uint32_t) count[e];
            if (left == 0) continue;
            V<int32_t, UE> en;
            int at = 0;
            for (int b = 0; b < blocks; ++b) {
                uint32_t w = (uint32_t) (uint16_t) hit[16 * b + e];
                while (w) {
                    const uint32_t bit = es::fbl(w);
                    w &= w - 1u;
                    en[2 + at++] = 16 * b + (int) bit;
                    --left;
                    if (at == UN || left == 0) {
                        en[0] = th * 16 + e;
                        en[1] = at;
                        es::block_store<int32_t, 8>(uni + 1 + u * UE, V<int32_t, 8>(en.template select<8, 1>(0)), A4);
                        es::block_store<int32_t, 2>(uni + 1 + u * UE + 8, V<int32_t, 2>(en.template select<2, 1>(8)), A4);
                        ++u;
                        at = 0;
                    }
                }
            }
        }
        if (th == 0) es::block_store<int32_t, 1>(uni, V<int32_t, 1>(total), A4);
    });
    return 0;
    NS_CATCH
}

int ns_q4n_experts_gu(ns_gpu* g, int form, const void* base, int64_t stride, int64_t up_off, const float* tails, const int32_t* ids, const int32_t* uni,
                      const float* x, int64_t xdiv, void* h, int64_t n, int64_t ff, int64_t K) {
    NS_TRY
    using namespace q4n;
    if (!fp4_form(form) || n % (4 * STEP) != 0 || ff % GR != 0 || K < 1 || K > MAXK) return ns_fail("ns_q4n_experts_gu: a form or shape it does not take");
    const ExArgs a{static_cast<const uint8_t*>(base), stride, up_off, tails, ids, uni, x, xdiv < 1 ? 1 : xdiv, static_cast<half*>(h), nullptr, (int) n, (int) ff, (int) K};
    if (form == Q4N_NVFP4) uni ? gu_launch<Q4N_NVFP4, false>(g->q, a) : gu_launch<Q4N_NVFP4, true>(g->q, a);
    else uni ? gu_launch<Q4N_Q2_0, false>(g->q, a) : gu_launch<Q4N_Q2_0, true>(g->q, a);
    return 0;
    NS_CATCH
}

int ns_q4n_experts_down(ns_gpu* g, int form, const void* base, int64_t stride, int64_t down_off, const float* tails, const int32_t* ids, const int32_t* uni,
                        const void* h, float* ys, int64_t n, int64_t ff, int64_t K) {
    NS_TRY
    using namespace q4n;
    if (!fp4_form(form) || ff % STEP != 0 || n % GR != 0 || K < 1 || K > MAXK) return ns_fail("ns_q4n_experts_down: a form or shape it does not take");
    const ExArgs a{static_cast<const uint8_t*>(base), stride, down_off, tails, ids, uni, nullptr, 1, const_cast<half*>(static_cast<const half*>(h)), ys, (int) n, (int) ff, (int) K};
    if (form == Q4N_NVFP4) uni ? down_launch<Q4N_NVFP4, false>(g->q, a) : down_launch<Q4N_NVFP4, true>(g->q, a);
    else uni ? down_launch<Q4N_Q2_0, false>(g->q, a) : down_launch<Q4N_Q2_0, true>(g->q, a);
    return 0;
    NS_CATCH
}

}  // extern "C"
