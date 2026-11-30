// tla/venc.cpp: the H3 video silo's padding for the video encoder's causal convolutions (silo.h; crates/h3/src/venc.rs):
// zeros in front along time, the spatial border reflected (the shared kernels' nsd_pad3d), optionally with the GroupNorm
// + SiLU before it folded in (the shared nsd_group_norm_silu: statistics per frame and group). The encoder at a
// Regenerate-2K draft (224 tiles of 17 x 256 x 256) spent ~57 of its ~99 s in those two shared kernels - the norm's
// statistics pass keeps 4 of 64 lanes busy at 128 channels (4 a group), the pad divides 64-bit indices per value - while
// its convolutions took ~31 s. Here: 16-byte vectors of 8 channels, 32-bit indices, the statistics in partial sums by
// part of a frame then folded per group, and the normalized values written straight into the padded volume (one pass less
// over a 0.3 GB buffer). The same formulas (float32 sums of x and x^2, var = E[x^2] - mean^2 clamped at 0, rsqrt(var +
// eps), silu(v) = v / (1 + exp(-v))), the sums in another order. Half precision only.
#include <cstdint>
#include <exception>
#include <string>

#include <sycl/sycl.hpp>
#include "../silo.h"

namespace ns_video_h3_silo {
int fail(const std::string& m);   // tla/fastvae.cpp
}

namespace {
constexpr int PARTS = 64;         // partial sums per frame
using H8 = sycl::vec<sycl::half, 8>;
}  // namespace

extern "C" {

int64_t ns_video_h3_silo_norm_pad_scratch(int64_t T, int64_t C, int64_t G) {
    return T * PARTS * C * 2 + T * G * 2;
}

int ns_video_h3_silo_norm_pad(void* queue, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, int64_t G, const float* weight,
                              const float* bias, float eps, float* scratch, int64_t scratch_floats, int64_t front, int64_t top,
                              int64_t bottom, int64_t left, int64_t right, void* out) try {
    using ns_video_h3_silo::fail;
    if (T <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    if (!queue || !x || !out) return fail("silo norm_pad: a null pointer");
    if (C % 8) return fail("silo norm_pad: channels in multiples of 8");
    if (top >= H || bottom >= H || left >= W || right >= W || front < 0 || top < 0 || bottom < 0 || left < 0 || right < 0)
        return fail("silo norm_pad: a reflected border wider than the volume");
    const int64_t To = T + front, Ho = H + top + bottom, Wo = W + left + right;
    if (To * Ho * Wo * C > INT32_MAX || T * H * W * C > INT32_MAX) return fail("silo norm_pad: over 2^31 values");
    const bool norm = weight != nullptr;
    if (norm && (G <= 0 || C % G || !bias || !scratch || scratch_floats < ns_video_h3_silo_norm_pad_scratch(T, C, G)))
        return fail("silo norm_pad: groups, the affine vectors and scratch for the statistics");
    auto* qu = static_cast<sycl::queue*>(queue);
    const int N = (int) (H * W), Cv = (int) (C / 8), Ci = (int) C, Gi = (int) G, cg = (int) (C / G);
    const H8* src = static_cast<const H8*>(x);
    H8* dst = static_cast<H8*>(out);
    float* part = scratch;                                   // [T, PARTS, C, 2]
    float* stat = scratch + T * PARTS * C * 2;               // [T, G, 2]: mean, rstd
    if (norm) {
        const int per = (N + PARTS - 1) / PARTS;
        qu->parallel_for(sycl::range<2>((size_t) (T * PARTS), (size_t) Cv), [=](sycl::id<2> id) {
            const int fp = (int) id[0], cv = (int) id[1], f = fp / PARTS, p = fp % PARTS;
            const int n0 = p * per, n1 = sycl::min(N, n0 + per);
            float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, s2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int n = n0; n < n1; ++n) {
                const H8 v = src[(f * N + n) * Cv + cv];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = (float) v[j];
                    s[j] += a;
                    s2[j] += a * a;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                part[((size_t) fp * Ci + cv * 8 + j) * 2] = s[j];
                part[((size_t) fp * Ci + cv * 8 + j) * 2 + 1] = s2[j];
            }
        });
        qu->parallel_for(sycl::range<1>((size_t) (T * G)), [=](sycl::id<1> id) {
            const int fg = (int) id[0], f = fg / Gi, g = fg % Gi;
            float s = 0.0f, s2 = 0.0f;
            for (int p = 0; p < PARTS; ++p)
                for (int j = 0; j < cg; ++j) {
                    const size_t i = ((size_t) (f * PARTS + p) * Ci + g * cg + j) * 2;
                    s += part[i];
                    s2 += part[i + 1];
                }
            const float cnt = (float) N * (float) cg, mean = s / cnt, var = sycl::fmax(s2 / cnt - mean * mean, 0.0f);
            stat[fg * 2] = mean;
            stat[fg * 2 + 1] = sycl::rsqrt(var + eps);
        });
    }
    const int Hi = (int) H, Wi = (int) W, Hoi = (int) Ho, Woi = (int) Wo, fr = (int) front, tp = (int) top, lf = (int) left;
    qu->parallel_for(sycl::range<2>((size_t) (To * Ho * Wo), (size_t) Cv), [=](sycl::id<2> id) {
        const int o = (int) id[0], cv = (int) id[1];
        const int t = o / (Hoi * Woi) - fr, h0 = (o / Woi) % Hoi - tp, w0 = o % Woi - lf;
        H8 r(sycl::half(0.0f));
        if (t >= 0) {
            const int h = h0 < 0 ? -h0 : (h0 >= Hi ? 2 * (Hi - 1) - h0 : h0);
            const int w = w0 < 0 ? -w0 : (w0 >= Wi ? 2 * (Wi - 1) - w0 : w0);
            const H8 v = src[((t * Hi + h) * Wi + w) * Cv + cv];
            if (norm) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int ch = cv * 8 + j, g = t * Gi + ch / cg;
                    const float a = ((float) v[j] - stat[g * 2]) * stat[g * 2 + 1] * weight[ch] + bias[ch];
                    r[j] = (sycl::half) (a / (1.0f + sycl::exp(-a)));
                }
            } else {
                r = v;
            }
        }
        dst[(size_t) o * Cv + cv] = r;
    });
    return 0;
} catch (const std::exception& e) {
    return ns_video_h3_silo::fail(std::string("silo norm_pad: ") + e.what());
}

}  // extern "C"
