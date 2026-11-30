// tla/causal.cpp: the H3 video silo's causal attention for the text encoder (silo.h; crates/h3/src/te.rs): Qwen3-VL
// 32B's 64 query heads over 8 key / value heads of 128, half precision, query row i over keys [0, i] - ARK's half prefill
// kernel on sycl-tla (kernels/diffusion/flash/flash.cpp's, its causal form, grouped heads by num_heads_kv). The shared
// diffusion kernels' causal attention (nsd_attention_causal: a work-group a head and query, one key at a time) is made
// for short prompts; a Regenerate-2K prompt carries the draft's ~6,000 vision tokens, where it took most of the encoder's
// time. Same arithmetic up to the order of the sums (both accumulate in float32).
#include <cmath>
#include <cstdint>
#include <exception>
#include <string>

#include <sycl/sycl.hpp>
#include "sycl_tla_sdpa.hpp"
#include "../silo.h"

namespace ns_video_h3_silo {
int fail(const std::string& m);          // tla/fastvae.cpp
void use_queue(sycl::queue* q);          // tla/fastvae.cpp
}  // namespace ns_video_h3_silo

extern "C" {

int ns_video_h3_silo_causal_supported(int64_t hq, int64_t hkv, int64_t d) {
    return d == 128 && hq > 0 && hkv > 0 && hq % hkv == 0;
}

int ns_video_h3_silo_causal(void* queue, const void* q, const void* k, const void* v, void* out, int64_t L, int64_t Hq, int64_t Hkv,
                            int64_t D, int64_t qs, int64_t kvs, int64_t os) try {
    using ns_video_h3_silo::fail;
    if (L <= 0) return 0;
    if (!queue || !q || !k || !v || !out) return fail("silo causal: a null pointer");
    if (!ns_video_h3_silo_causal_supported(Hq, Hkv, D)) return fail("silo causal: heads of 128, query heads a multiple of the key heads");
    if (qs < Hq * D || kvs < Hkv * D || os < Hq * D) return fail("silo causal: a row stride shorter than its row");
    if (L * qs > INT32_MAX || L * kvs > INT32_MAX || L * os > INT32_MAX) return fail("silo causal: over 2^31 elements");
    ns_video_h3_silo::use_queue(static_cast<sycl::queue*>(queue));
    ark::detail::Options o;
    o.q = q; o.k = k; o.v = v; o.o = out;
    o.batch = 1;
    o.num_heads_q = (int) Hq;
    o.num_heads_kv = (int) Hkv;
    o.seq_len_qo = o.seq_len_kv = (int) L;
    o.head_size_qk = o.head_size_vo = (int) D;
    o.softmax_scale = 1.0f / std::sqrt((float) D);
    o.is_causal = true;
    o.use_tensor_strides = true;
    o.q_stride_s = (int) qs; o.q_stride_h = (int) D; o.q_stride_b = (int) (L * qs);
    o.k_stride_s = (int) kvs; o.k_stride_h = (int) D; o.k_stride_b = (int) (L * kvs);
    o.v_stride_s = (int) kvs; o.v_stride_h = (int) D; o.v_stride_b = (int) (L * kvs);
    o.o_stride_s = (int) os; o.o_stride_h = (int) D; o.o_stride_b = (int) (L * os);
    using half = cute::half_t;
    if (ark::detail::launch_prefill_kernel_128<true, false, false, half, half, half>(o) != 0) return fail("silo causal: the kernel refused the problem");
    return 0;
} catch (const std::exception& e) {
    return ns_video_h3_silo::fail(std::string("silo causal: ") + e.what());
}

}  // extern "C"
