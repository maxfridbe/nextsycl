// tla/requant.cpp: the H3 video silo's LoRA merge for the streamed int8 blocks (silo.h; crates/h3/src/dit.rs `merge`): an
// int8 ConvRot matrix (ComfyUI's int8_convrot: W = (q s) H per 256 features, s one float32 scale a row) plus a LoRA delta
// already in the rotated basis (B (A H), bfloat16, made by the shared linear) quantized again row by row as the checkpoint
// was made: s' = max|q s + d| / 127, q' = round((q s + d) / s') clamped to [-127, 127]. In place, on the card copy of a
// block that is about to run (the next time the block streams it is read from the file again).
#include <cstdint>
#include <exception>
#include <string>

#include <sycl/sycl.hpp>
#include "../silo.h"

namespace ns_video_h3_silo {
int fail(const std::string& m);   // tla/fastvae.cpp
}

extern "C" {

int ns_video_h3_silo_requant(void* queue, int8_t* w, float* scale, const void* delta, int64_t N, int64_t K) try {
    using ns_video_h3_silo::fail;
    if (N <= 0 || K <= 0) return 0;
    if (!queue || !w || !scale || !delta) return fail("silo requant: a null pointer");
    if (N * K > INT32_MAX) return fail("silo requant: over 2^31 values");
    auto* qu = static_cast<sycl::queue*>(queue);
    const uint16_t* d = static_cast<const uint16_t*>(delta);
    const int Ki = (int) K;
    constexpr int WG = 256;
    qu->parallel_for(sycl::nd_range<1>((size_t) (N * WG), WG), [=](sycl::nd_item<1> it) {
        const int r = (int) it.get_group(0), lid = (int) it.get_local_id(0);
        const float s = scale[r];
        int8_t* row = w + (size_t) r * Ki;
        const uint16_t* dr = d + (size_t) r * Ki;
        auto val = [&](int k) { return (float) row[k] * s + sycl::bit_cast<float>((uint32_t) dr[k] << 16); };
        float m = 0.0f;
        for (int k = lid; k < Ki; k += WG) m = sycl::fmax(m, sycl::fabs(val(k)));
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        const float s2 = m > 0.0f ? m / 127.0f : 1.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
        // a lane writes only the values it read itself
        for (int k = lid; k < Ki; k += WG) row[k] = (int8_t) sycl::clamp(sycl::round(val(k) * inv), -127.0f, 127.0f);
        if (lid == 0) scale[r] = s2;
    });
    return 0;
} catch (const std::exception& e) {
    return ns_video_h3_silo::fail(std::string("silo requant: ") + e.what());
}

}  // extern "C"
