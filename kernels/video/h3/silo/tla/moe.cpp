// tla/moe.cpp: the H3 video silo's two kernels for the MoE MLP of the Agnes shared + 8 routed experts conversion (silo.h;
// crates/h3/src/moe.rs): the router's scores in float32, and the routed experts' rows added back into the stream in
// token order. Plain SYCL, built with the silo's sycl-tla sources (one library, dist/silo/libnextsycl-h3.so); calls take
// the GPU's SYCL queue and say why they failed in ns_video_h3_silo_error(). The rows' gather before the experts is the
// silo's `gather` (tla/gather.cpp).
#include <cstdint>
#include <exception>
#include <string>

#include <sycl/sycl.hpp>
#include "../silo.h"

namespace ns_video_h3_silo {
int fail(const std::string& m);   // tla/fastvae.cpp
}

namespace {
inline float bf16_to_f32(uint16_t b) { return sycl::bit_cast<float>((uint32_t) b << 16); }
// round to nearest even, as PyTorch's bfloat16 cast does (a NaN kept a NaN)
inline uint16_t f32_to_bf16(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t) ((u >> 16) | 0x40);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace

extern "C" {

int ns_video_h3_silo_moe_supported(int64_t width, int64_t experts) {
    return width > 0 && width % 8 == 0 && experts > 0 && experts <= ns_video_h3_silo_moe_max_experts ? 1 : 0;
}

int ns_video_h3_silo_moe_logits(void* queue, const void* h, int64_t S, int64_t C, const float* router, int64_t E, float* out) try {
    using ns_video_h3_silo::fail;
    if (S <= 0) return S == 0 ? 0 : fail("silo moe_logits: bad rows");
    if (!queue || !h || !router || !out) return fail("silo moe_logits: a null pointer");
    if (!ns_video_h3_silo_moe_supported(C, E)) return fail("silo moe_logits: width a multiple of 8, at most 16 experts");
    if (S > INT32_MAX || C > INT32_MAX) return fail("silo moe_logits: too many rows");
    auto* qu = static_cast<sycl::queue*>(queue);
    const uint16_t* x = static_cast<const uint16_t*>(h);
    constexpr int WG = 256;
    constexpr int EM = ns_video_h3_silo_moe_max_experts;
    const int Ci = (int) C, Ei = (int) E;
    // a work-group a token: each lane a strided share of the row against every expert's row, then one sum per expert
    qu->parallel_for(sycl::nd_range<1>((size_t) S * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const uint16_t* row = x + r * Ci;
        float acc[EM];
        for (int e = 0; e < EM; ++e) acc[e] = 0.0f;
        for (int k = lid; k < Ci; k += WG) {
            const float v = bf16_to_f32(row[k]);
            for (int e = 0; e < EM; ++e)
                if (e < Ei) acc[e] += v * router[(int64_t) e * Ci + k];
        }
        for (int e = 0; e < EM; ++e) {
            if (e >= Ei) break;
            const float s = sycl::reduce_over_group(it.get_group(), acc[e], sycl::plus<float>());
            if (lid == 0) out[r * Ei + e] = s;
        }
    });
    return 0;
} catch (const std::exception& e) {
    return ns_video_h3_silo::fail(std::string("ns_video_h3_silo_moe_logits: ") + e.what());
}

int ns_video_h3_silo_moe_scatter_add(void* queue, void* dst, int64_t dst_stride, const int32_t* didx, const void* src, int64_t src_stride,
                                     const int32_t* sidx, int64_t n, int64_t width, int64_t dst_rows, int64_t src_rows) try {
    using ns_video_h3_silo::fail;
    if (n <= 0) return n == 0 ? 0 : fail("silo moe_scatter_add: bad rows");
    if (!queue || !dst || !src || !didx || !sidx) return fail("silo moe_scatter_add: a null pointer");
    if (width <= 0 || dst_stride < width || src_stride < width || dst_rows <= 0 || src_rows <= 0) return fail("silo moe_scatter_add: bad sizes");
    if (n > INT32_MAX || width > INT32_MAX) return fail("silo moe_scatter_add: too many rows");
    auto* qu = static_cast<sycl::queue*>(queue);
    uint16_t* d = static_cast<uint16_t*>(dst);
    const uint16_t* s = static_cast<const uint16_t*>(src);
    const size_t wg = 256;
    const size_t inner = (size_t) ((width + (int64_t) wg - 1) / (int64_t) wg) * wg;
    qu->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) n, inner), sycl::range<2>(1, wg)), [=](sycl::nd_item<2> it) {
        const int64_t i = (int64_t) it.get_global_id(0), c = (int64_t) it.get_global_id(1);
        if (c >= width) return;
        const int64_t to = didx[i], from = sidx[i];
        // an index outside its buffer is skipped (never read or written past it)
        if (to < 0 || to >= dst_rows || from < 0 || from >= src_rows) return;
        uint16_t* p = d + to * dst_stride + c;
        *p = f32_to_bf16(bf16_to_f32(*p) + bf16_to_f32(s[from * src_stride + c]));
    });
    return 0;
} catch (const std::exception& e) {
    return ns_video_h3_silo::fail(std::string("ns_video_h3_silo_moe_scatter_add: ") + e.what());
}

}  // extern "C"
