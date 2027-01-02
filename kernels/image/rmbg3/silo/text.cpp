// text.cpp: the text encoder's causal attention for the RMBG-3.0 silo (silo.h). The shared nsd_attention_causal gives a
// work-group a query and walks its keys one at a time, a reduction a key: 8 ms a layer on the B70 at 635 tokens, most of
// what the encoder took. Here the same scores and sums are two float32 products a group of heads (oneDNN) about one
// softmax over each row's keys up to itself.
#include "dnn.hpp"
#include "silo.h"

#include <cmath>

namespace {
constexpr int64_t D = 128;
constexpr int WG = 128;

// by key / value head g: q [g][its heads x L][D], k [g][D][L], v [g][L][D], the scores [g][heads x L][L], the sums as q
struct Bufs {
    size_t floats = 0;
    float* all = nullptr;
};
std::map<ns_gpu*, Bufs> bufs;
std::mutex mu;

float* room(ns_gpu* g, size_t floats) {
    std::lock_guard<std::mutex> lk(mu);
    Bufs& b = bufs[g];
    if (floats <= b.floats) return b.all;
    g->q.wait();
    if (b.all) sycl::free(b.all, g->q);
    b.all = sycl::malloc_device<float>(floats, g->q);
    b.floats = b.all ? floats : 0;
    return b.all;
}
}  // namespace

extern "C" {

int ns_image_rmbg3_silo_causal(ns_gpu* g, const float* q, const float* k, const float* v, int64_t L, int64_t Hq, int64_t Hkv, int64_t stride, float* out) {
    NS_TRY
    using namespace rmbg3;
    if (L <= 0) return 0;
    if (Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_image_rmbg3_silo_causal: Hq a multiple of Hkv");
    const int64_t P = Hq / Hkv, R = P * L;
    const size_t nq = (size_t) (Hq * L * D), nk = (size_t) (Hkv * L * D), ns = (size_t) (Hkv * R * L);
    float* qh = room(g, 2 * nq + 2 * nk + ns);
    if (!qh) return ns_fail("ns_image_rmbg3_silo_causal: no device memory for the scores");
    float *kh = qh + nq, *vh = kh + nk, *oh = vh + nk, *sc = oh + nq;
    g->q.parallel_for(sycl::range<3>((size_t) Hq, (size_t) L, (size_t) D), [=](sycl::id<3> id) {
        qh[(id[0] * L + id[1]) * D + id[2]] = q[id[1] * stride + id[0] * D + id[2]];
    });
    g->q.parallel_for(sycl::range<3>((size_t) Hkv, (size_t) L, (size_t) D), [=](sycl::id<3> id) {
        const size_t from = id[1] * stride + id[0] * D + id[2];
        kh[(id[0] * D + id[2]) * L + id[1]] = k[from];
        vh[(id[0] * L + id[1]) * D + id[2]] = v[from];
    });
    Dnn& d = dnn(g);
    const auto F32 = memory::data_type::f32;
    const memory::desc qm({Hkv, R, D}, F32, tag::abc), km({Hkv, D, L}, F32, tag::abc), sm({Hkv, R, L}, F32, tag::abc), vm({Hkv, L, D}, F32, tag::abc);
    if (run(g, d, prim(d, {1, Hkv, R, L}, qm, km, sm, {}), {{DNNL_ARG_SRC, mem(qm, d.eng, qh)}, {DNNL_ARG_WEIGHTS, mem(km, d.eng, kh)}, {DNNL_ARG_DST, mem(sm, d.eng, sc)}}) != 0) return -1;
    // each row's softmax over the keys up to its own
    const float scale = 1.0f / std::sqrt((float) D);
    g->q.parallel_for(sycl::nd_range<1>((size_t) (Hkv * R) * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0), last = r % L, l = it.get_local_id(0);
        float* row = sc + r * L;
        float m = -INFINITY;
        for (int64_t j = l; j <= last; j += WG) m = sycl::fmax(m, row[j]);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float s = 0.0f;
        for (int64_t j = l; j <= last; j += WG) s += sycl::exp((row[j] - m) * scale);
        const float inv = 1.0f / sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        for (int64_t j = l; j < L; j += WG) row[j] = j <= last ? sycl::exp((row[j] - m) * scale) * inv : 0.0f;
    });
    if (run(g, d, prim(d, {2, Hkv, R, L}, sm, vm, qm, {}), {{DNNL_ARG_SRC, mem(sm, d.eng, sc)}, {DNNL_ARG_WEIGHTS, mem(vm, d.eng, vh)}, {DNNL_ARG_DST, mem(qm, d.eng, oh)}}) != 0) return -1;
    g->q.parallel_for(sycl::range<3>((size_t) Hq, (size_t) L, (size_t) D), [=](sycl::id<3> id) {
        out[(id[1] * Hq + id[0]) * D + id[2]] = oh[(id[0] * L + id[1]) * D + id[2]];
    });
    return 0;
    } catch (const dnnl::error& e) { return ns_fail(std::string("oneDNN (causal attention): ") + e.what());
    NS_CATCH
}

}  // extern "C"
