// c3.cpp: the Cosmos3 engine's own kernels - what the shared diffusion kernels (nsd) do not have: the packed
// weights' int8 rows to half, GQA keys and values spread to every query head, rows of float32 added; the video VAE's
// (Wan2.2's decoder) stream padding, channel RMS norm, 2x nearest upsample, DupUp3D shortcut, time interleave and
// the unpatchified output; the sound decoder's SnakeBeta. Every loop is bounded by its arguments; each kernel is
// checked against the reference stage it serves (docs/ports/cosmos3-nano.md).
#include "ns.h"
#include "ns_internal.hpp"
#include "c3.h"

#include <sycl/sycl.hpp>
#include <cstring>
#include <limits>

namespace {
using half = sycl::half;

// float32 rounded to bfloat16 (round to nearest even), kept as float32
inline float bf16_round(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
}  // namespace

extern "C" {

// ---- the transformer's --------------------------------------------------------------------------------------------

int ns_video_c3_i8_rows_half(ns_gpu* g, const int8_t* q, const float* s, int64_t rows, int64_t cols, void* out) {
    NS_TRY
    if (rows <= 0 || cols <= 0) return 0;
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<2>((size_t) rows, (size_t) cols), [=](sycl::id<2> id) {
        const size_t i = id[0] * (size_t) cols + id[1];
        o[i] = (half) bf16_round((float) q[i] * s[id[0]]);
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_kv_expand(ns_gpu* g, const void* src, int64_t src_rs, int64_t rows, int64_t hkv, int64_t rep, int64_t D, void* dst, int64_t dst_rs) {
    NS_TRY
    if (rows <= 0) return 0;
    if (hkv <= 0 || rep <= 0 || D <= 0 || D % 8 != 0) return ns_fail("ns_video_c3_kv_expand: heads, a repeat and D a multiple of 8");
    const half* s = (const half*) src;
    half* d = (half*) dst;
    const int64_t hq = hkv * rep, d8 = D / 8;
    // 8 halves a work-item
    g->q.parallel_for(sycl::range<2>((size_t) rows, (size_t) (hq * d8)), [=](sycl::id<2> id) {
        const int64_t r = id[0], h = id[1] / d8, j = id[1] % d8;
        const half* a = s + r * src_rs + (h / rep) * D + j * 8;
        half* b = d + r * dst_rs + h * D + j * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) b[k] = a[k];
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_attn_causal(ns_gpu* g, const void* q, int64_t qs, const void* k, const void* v, int64_t kvs, int64_t L, int64_t Hq, int64_t Hkv,
                            void* out, int64_t o_rs) {
    NS_TRY
    if (L <= 0) return 0;
    if (Hq <= 0 || Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_video_c3_attn_causal: Hq a multiple of Hkv");
    constexpr int SG = 16, PER = 8, ROWS = 8;  // 128 features: 8 a lane; 8 (head, row) pairs a work-group
    const half* Q = (const half*) q;
    const half* K = (const half*) k;
    const half* V = (const half*) v;
    half* O = (half*) out;
    const int64_t pairs = Hq * L, rep = Hq / Hkv;
    const size_t groups = (size_t) ((pairs + ROWS - 1) / ROWS);
    const float scale = 1.0f / sycl::sqrt(128.0f);
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * ROWS * SG), sycl::range<1>(ROWS * SG)),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const int64_t p = (int64_t) it.get_group(0) * ROWS + sg.get_group_linear_id();
        if (p >= pairs) return;
        const int64_t h = p / L, i = p % L, kh = h / rep;
        const int l = (int) sg.get_local_linear_id();
        float qd[PER], acc[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            qd[j] = (float) Q[i * qs + h * 128 + l * PER + j] * scale;
            acc[j] = 0.0f;
        }
        float m = -std::numeric_limits<float>::infinity(), den = 0.0f;
        for (int64_t j = 0; j <= i; ++j) {
            const half* kr = K + j * kvs + kh * 128 + l * PER;
            float s = 0.0f;
#pragma unroll
            for (int e = 0; e < PER; ++e) s += qd[e] * (float) kr[e];
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float mn = sycl::fmax(m, s), a = sycl::exp(m - mn), w = sycl::exp(s - mn);
            const half* vr = V + j * kvs + kh * 128 + l * PER;
#pragma unroll
            for (int e = 0; e < PER; ++e) acc[e] = acc[e] * a + w * (float) vr[e];
            den = den * a + w;
            m = mn;
        }
#pragma unroll
        for (int e = 0; e < PER; ++e) O[i * o_rs + h * 128 + l * PER + e] = (half) (acc[e] / den);
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_add_row(ns_gpu* g, float* x, int64_t M, int64_t C, const float* v) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) M, (size_t) C), [=](sycl::id<2> id) { x[id[0] * C + id[1]] += v[id[1]]; });
    return 0;
    NS_CATCH
}

int ns_video_c3_to_half(ns_gpu* g, const float* x, void* out, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { o[i] = (half) x[i]; });
    return 0;
    NS_CATCH
}

int ns_video_c3_to_float(ns_gpu* g, const void* x, float* out, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    const half* p = (const half*) x;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { out[i] = (float) p[i]; });
    return 0;
    NS_CATCH
}

int ns_video_c3_add_f32(ns_gpu* g, float* x, const float* y, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { x[i] += y[i]; });
    return 0;
    NS_CATCH
}

// ---- the video VAE's ----------------------------------------------------------------------------------------------

int ns_video_c3_pad_stream(ns_gpu* g, const void* prev, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, int sp, void* out) {
    NS_TRY
    if (T <= 0 || H <= 0 || W <= 0 || C <= 0 || sp < 0 || sp > 1) return ns_fail("ns_video_c3_pad_stream: a volume and a border of 0 or 1");
    const half* p = (const half*) prev;
    const half* s = (const half*) x;
    half* o = (half*) out;
    const int64_t Hp = H + 2 * sp, Wp = W + 2 * sp;
    g->q.parallel_for(sycl::range<3>((size_t) (T + 2), (size_t) (Hp * Wp), (size_t) C), [=](sycl::id<3> id) {
        const int64_t t = id[0], y = (int64_t) id[1] / Wp - sp, xx = (int64_t) id[1] % Wp - sp, c = id[2];
        half v = (half) 0.0f;
        if (y >= 0 && y < H && xx >= 0 && xx < W) {
            const int64_t at = (y * W + xx) * C + c;
            if (t >= 2) v = s[(t - 2) * H * W * C + at];
            else if (p) v = p[t * H * W * C + at];
        }
        o[((size_t) t * Hp * Wp + id[1]) * C + c] = v;
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_rms_channels(ns_gpu* g, const void* x, int64_t N, int64_t C, const float* gamma, int silu, void* out) {
    NS_TRY
    constexpr int WG = 64, PER = 16;  // a voxel's up to 1,024 channels in registers
    if (C <= 0 || C > (int64_t) WG * PER) return ns_fail("ns_video_c3_rms_channels: 1 to 1024 channels");
    if (N <= 0) return 0;
    const half* s = (const half*) x;
    half* o = (half*) out;
    const float root = sycl::sqrt((float) C);
    if (C % 16 == 0 && C <= 512) {
        // a sub-group of 16 a voxel, 16 voxels a work-group (as hv15.cpp's, the same norm)
        constexpr int SG = 16, VOX = 16, MAXP = 32;
        const int per = (int) (C / SG);
        const size_t groups = (size_t) ((N + VOX - 1) / VOX);
        g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * VOX * SG), sycl::range<1>(VOX * SG)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0) * VOX + sg.get_group_linear_id();
            if (r >= N) return;
            const int l = (int) sg.get_local_linear_id();
            float v[MAXP];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < MAXP; ++j) {
                if (j < per) {
                    v[j] = (float) s[r * C + j * SG + l];
                    ss += v[j] * v[j];
                }
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float k = root / sycl::fmax(sycl::sqrt(ss), 1e-12f);
#pragma unroll
            for (int j = 0; j < MAXP; ++j) {
                if (j < per) {
                    const int64_t i = (int64_t) j * SG + l;
                    float y = v[j] * k * gamma[i];
                    if (silu) y = y / (1.0f + sycl::exp(-y));
                    o[r * C + i] = (half) y;
                }
            }
        });
        return 0;
    }
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) N * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const size_t r = it.get_group(0);
        const int l = (int) it.get_local_id(0);
        float v[PER];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t i = (int64_t) j * WG + l;
            v[j] = i < C ? (float) s[r * C + i] : 0.0f;
            ss += v[j] * v[j];
        }
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float k = root / sycl::fmax(sycl::sqrt(ss), 1e-12f);
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t i = (int64_t) j * WG + l;
            if (i < C) {
                float y = v[j] * k * gamma[i];
                if (silu) y = y / (1.0f + sycl::exp(-y));
                o[r * C + i] = (half) y;
            }
        }
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_up2(ns_gpu* g, const void* x, int64_t N, int64_t H, int64_t W, int64_t C, void* out) {
    NS_TRY
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    const half* s = (const half*) x;
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<3>((size_t) N, (size_t) (4 * H * W), (size_t) C), [=](sycl::id<3> id) {
        const int64_t n = id[0], p = id[1], yo = p / (2 * W), xo = p % (2 * W);
        o[((size_t) n * 4 * H * W + p) * C + id[2]] = s[((n * H + yo / 2) * W + xo / 2) * C + id[2]];
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_dupup_add(ns_gpu* g, void* out, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t Co, int64_t ft, int64_t fs,
                          int64_t skip) {
    NS_TRY
    const int64_t fac = ft * fs * fs;
    if (T <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || ft <= 0 || fs <= 0 || (Co * fac) % Ci != 0 || skip < 0 || skip >= T * ft)
        return ns_fail("ns_video_c3_dupup_add: Co x factor a multiple of Ci");
    const int64_t rep = Co * fac / Ci, To = T * ft - skip, Ho = H * fs, Wo = W * fs;
    half* o = (half*) out;
    const half* s = (const half*) x;
    g->q.parallel_for(sycl::range<3>((size_t) To, (size_t) (Ho * Wo), (size_t) Co), [=](sycl::id<3> id) {
        const int64_t tf = (int64_t) id[0] + skip, t = tf / ft, it = tf % ft;
        const int64_t ho = (int64_t) id[1] / Wo, wo = (int64_t) id[1] % Wo, h = ho / fs, ih = ho % fs, w = wo / fs, iw = wo % fs;
        const int64_t oc = id[2], cp = ((oc * ft + it) * fs + ih) * fs + iw, ci = cp / rep;
        const size_t at = ((size_t) id[0] * Ho * Wo + id[1]) * Co + oc;
        o[at] = (half) ((float) o[at] + (float) s[((t * H + h) * W + w) * Ci + ci]);
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_time_interleave(ns_gpu* g, const void* x, int64_t T, int64_t P, int64_t C, void* out) {
    NS_TRY
    if (T <= 0 || P <= 0 || C <= 0) return 0;
    const half* s = (const half*) x;
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<3>((size_t) (2 * T), (size_t) P, (size_t) C), [=](sycl::id<3> id) {
        const int64_t to = id[0], t = to / 2, j = to % 2;
        o[((size_t) to * P + id[1]) * C + id[2]] = s[((size_t) t * P + id[1]) * 2 * C + j * C + id[2]];
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_unpatch_out(ns_gpu* g, const void* x, int64_t F, int64_t h, int64_t w, float* out) {
    NS_TRY
    if (F <= 0 || h <= 0 || w <= 0) return 0;
    const half* s = (const half*) x;
    const int64_t H = 2 * h, W = 2 * w;
    g->q.parallel_for(sycl::range<3>(3, (size_t) F, (size_t) (H * W)), [=](sycl::id<3> id) {
        const int64_t c = id[0], f = id[1], Y = (int64_t) id[2] / W, X = (int64_t) id[2] % W;
        const int64_t y = Y / 2, b = Y % 2, xx = X / 2, a = X % 2;
        float v = (float) s[((f * h + y) * w + xx) * 12 + c * 4 + a * 2 + b];
        v = sycl::fmin(sycl::fmax(v, -1.0f), 1.0f);
        out[((size_t) c * F + f) * H * W + id[2]] = v * 0.5f + 0.5f;
    });
    return 0;
    NS_CATCH
}

// ---- the video VAE's encoder --------------------------------------------------------------------------------------

int ns_video_c3_patch_in(ns_gpu* g, const float* x, int64_t F, int64_t H, int64_t W, void* out) {
    NS_TRY
    if (F <= 0 || H <= 0 || W <= 0 || H % 2 || W % 2) return ns_fail("ns_video_c3_patch_in: even sides");
    half* o = (half*) out;
    const int64_t h = H / 2, w = W / 2;
    g->q.parallel_for(sycl::range<3>((size_t) F, (size_t) (h * w), 12), [=](sycl::id<3> id) {
        const int64_t f = id[0], y = (int64_t) id[1] / w, xx = (int64_t) id[1] % w, ch = id[2];
        const int64_t c = ch / 4, a = (ch / 2) % 2, b = ch % 2;
        o[((size_t) f * h * w + id[1]) * 12 + ch] = (half) x[((size_t) c * F + f) * H * W + (2 * y + b) * W + 2 * xx + a];
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_pad_rb(ns_gpu* g, const void* x, int64_t N, int64_t H, int64_t W, int64_t C, void* out) {
    NS_TRY
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    const half* s = (const half*) x;
    half* o = (half*) out;
    const int64_t Hp = H + 1, Wp = W + 1;
    g->q.parallel_for(sycl::range<3>((size_t) N, (size_t) (Hp * Wp), (size_t) C), [=](sycl::id<3> id) {
        const int64_t y = (int64_t) id[1] / Wp, xx = (int64_t) id[1] % Wp;
        o[((size_t) id[0] * Hp * Wp + id[1]) * C + id[2]] = (y < H && xx < W) ? s[(((size_t) id[0] * H + y) * W + xx) * C + id[2]] : (half) 0.0f;
    });
    return 0;
    NS_CATCH
}

int ns_video_c3_avgdown_add(ns_gpu* g, void* out, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t Co, int64_t ft, int64_t fs) {
    NS_TRY
    const int64_t fac = ft * fs * fs;
    if (T <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || ft <= 0 || fs <= 0 || (Ci * fac) % Co != 0 || H % fs || W % fs)
        return ns_fail("ns_video_c3_avgdown_add: Ci x factor a multiple of Co, sides multiples of fs");
    const int64_t gs = Ci * fac / Co, pad = (ft - T % ft) % ft, To = (T + pad) / ft, Ho = H / fs, Wo = W / fs;
    half* o = (half*) out;
    const half* s = (const half*) x;
    g->q.parallel_for(sycl::range<3>((size_t) To, (size_t) (Ho * Wo), (size_t) Co), [=](sycl::id<3> id) {
        const int64_t t = id[0], ho = (int64_t) id[1] / Wo, wo = (int64_t) id[1] % Wo, oc = id[2];
        float acc = 0.0f;
        for (int64_t j = 0; j < gs; ++j) {
            const int64_t m = oc * gs + j, iw = m % fs, ih = (m / fs) % fs, it = (m / (fs * fs)) % ft, c = m / fac;
            const int64_t tf = t * ft + it - pad;
            if (tf >= 0) acc += (float) s[(((size_t) tf * H + ho * fs + ih) * W + wo * fs + iw) * Ci + c];
        }
        const size_t at = ((size_t) t * Ho * Wo + id[1]) * Co + oc;
        o[at] = (half) ((float) o[at] + acc / (float) gs);
    });
    return 0;
    NS_CATCH
}

// ---- the sound decoder's ------------------------------------------------------------------------------------------

int ns_video_c3_snake_beta(ns_gpu* g, const float* x, int64_t C, int64_t L, const float* alpha, const float* inv_beta, float* out) {
    NS_TRY
    if (C <= 0 || L <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) C, (size_t) L), [=](sycl::id<2> id) {
        const size_t i = id[0] * (size_t) L + id[1];
        const float v = x[i], s = sycl::sin(alpha[id[0]] * v);
        out[i] = v + inv_beta[id[0]] * s * s;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
