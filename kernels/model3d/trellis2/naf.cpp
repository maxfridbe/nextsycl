// naf.cpp (and MoGe-2's convolution helpers: im2col3 with replicate padding, relu, space2, up2): NAF (valeoai/NAF, Apache-2.0: "neighborhood attention filtering"), the image-guided feature upsampler Pixal3D
// conditions its shape and texture stages on - this engine's own kernels for it, written from the model's definition:
// its picture encoder's 3 x 3 reflect-padded patches (the products are oneDNN's), its group norms (8 groups) with SiLU,
// the average pools, the axial rotary embedding of its queries, and the attention itself, evaluated only where Pixal3D
// samples the upsampled map. NAF's attention is NATTEN's 2-D neighbourhood attention, 9 x 9, dilation = the upsampling
// factor, on keys and values resized nearest-exact from the low-res grid: a query pixel (i, j) attends to the 9 x 9
// low-res cells starting at (clamp(i / d - 4, 0, h - 9), clamp(j / d - 4, 0, w - 9)) - NATTEN's window, clamped inside
// the grid. Every loop is bounded by its arguments; each kernel is checked against the reference's NAF
// (reference/pixal3d/ref.py --naf, `nextsycl model3d check DIR --model pixal3d --stages naf`).
#include "ns.h"
#include "ns_internal.hpp"
#include "t2.h"

#include <sycl/sycl.hpp>
#include <algorithm>

extern "C" {

int ns_model3d_trellis2_im2col3(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, int64_t row0, int64_t rows, int pad, float* out) {
    NS_TRY
    if (rows <= 0) return 0;
    if (H < 2 || W < 2 || C <= 0) return ns_fail("ns_model3d_trellis2_im2col3: a map of at least 2 x 2");
    if (pad != 0 && pad != 1) return ns_fail("ns_model3d_trellis2_im2col3: padding 0 (reflect) or 1 (replicate)");
    const int64_t K = C * 9;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * K)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0], r = t / K, col = t % K;
        const int64_t p = row0 + r, i = p / W, j = p % W;
        const int64_t c = col / 9, ky = (col % 9) / 3, kx = col % 3;
        // reflect padding: -1 -> 1, H -> H - 2; replicate: -1 -> 0, H -> H - 1
        int64_t y = i + ky - 1, xx = j + kx - 1;
        if (pad == 0) {
            y = y < 0 ? -y : (y >= H ? 2 * H - 2 - y : y);
            xx = xx < 0 ? -xx : (xx >= W ? 2 * W - 2 - xx : xx);
        } else {
            y = sycl::clamp(y, (int64_t) 0, H - 1);
            xx = sycl::clamp(xx, (int64_t) 0, W - 1);
        }
        out[t] = x[(y * W + xx) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_naf_gn_partial(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t G, int64_t B, float* partial) {
    NS_TRY
    if (N <= 0 || G <= 0 || B <= 0 || C % G != 0) return ns_fail("ns_model3d_trellis2_naf_gn_partial: channels a multiple of the groups");
    constexpr int WG = 256;
    const int64_t cg = C / G, per = (N + B - 1) / B;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (G * B * WG)), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t grp = (int64_t) it.get_group(0), gi = grp / B, b = grp % B;
        const int64_t p0 = b * per, p1 = sycl::min(N, p0 + per);
        const int64_t n = (p1 > p0 ? p1 - p0 : 0) * cg;
        float s = 0.f, s2 = 0.f;
        for (int64_t t = (int64_t) it.get_local_id(0); t < n; t += WG) {
            const float v = x[(p0 + t / cg) * C + gi * cg + t % cg];
            s += v;
            s2 += v * v;
        }
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        s2 = sycl::reduce_over_group(it.get_group(), s2, sycl::plus<float>());
        if (it.get_local_id(0) == 0) {
            partial[2 * grp] = s;
            partial[2 * grp + 1] = s2;
        }
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_naf_gn_silu(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t G, const float* mean, const float* rstd,
                                    const float* gamma, const float* beta, float* out) {
    NS_TRY
    if (N <= 0) return 0;
    if (G <= 0 || C % G != 0) return ns_fail("ns_model3d_trellis2_naf_gn_silu: channels a multiple of the groups");
    const int64_t cg = C / G;
    g->q.parallel_for(sycl::range<1>((size_t) (N * C)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0], c = t % C, gi = c / cg;
        const float y = (x[t] - mean[gi]) * rstd[gi] * gamma[c] + beta[c];
        out[t] = y / (1.f + sycl::exp(-y));
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_naf_concat_pool(ns_gpu* g, const float* a, int64_t Ca, const float* b, int64_t Cb, int64_t H, int64_t W, int64_t f,
                                        float* out) {
    NS_TRY
    if (f <= 0 || H % f != 0 || W % f != 0) return ns_fail("ns_model3d_trellis2_naf_concat_pool: a factor dividing the map");
    const int64_t Ho = H / f, Wo = W / f, C = Ca + Cb;
    if (Ho * Wo * C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (Ho * Wo * C)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0], c = t % C, p = t / C, i = p / Wo, j = p % Wo;
        const float* src = c < Ca ? a : b;
        const int64_t cs = c < Ca ? Ca : Cb, cc = c < Ca ? c : c - Ca;
        float s = 0.f;
        for (int64_t y = 0; y < f; ++y)
            for (int64_t xx = 0; xx < f; ++xx) s += src[((i * f + y) * W + j * f + xx) * cs + cc];
        out[t] = s / (float) (f * f);
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_naf_rope(ns_gpu* g, float* x, int64_t H, int64_t W, int64_t heads, int64_t D, const float* periods) {
    NS_TRY
    if (D % 4 != 0 || D > 256) return ns_fail("ns_model3d_trellis2_naf_rope: a head of a multiple of 4, at most 256");
    const int64_t half = D / 2, q4 = D / 4;
    if (H * W * heads <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (H * W * heads * half)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0], d = t % half, n = (t / half) % heads, p = t / (half * heads);
        const int64_t i = p / W, j = p % W;
        // the pixel's centre in [-1, 1] per axis (rows, then columns), D / 4 frequencies each: features [0, D/4) turn with
        // the row, [D/4, D/2) with the column, each paired with the feature D / 2 further on
        const float cy = ((float) i + 0.5f) / (float) H * 2.f - 1.f, cx = ((float) j + 0.5f) / (float) W * 2.f - 1.f;
        const float a = 2.f * 3.14159265358979323846f * (d < q4 ? cy : cx) / periods[d % q4];
        const float cs = sycl::cos(a), sn = sycl::sin(a);
        float* r = x + p * heads * D + n * D;
        const float x1 = r[d], x2 = r[d + half];
        r[d] = x1 * cs - x2 * sn;
        r[d + half] = x2 * cs + x1 * sn;
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_naf_sample(ns_gpu* g, const float* q, int64_t O, const float* k, const float* v, int64_t h, int64_t w, int64_t heads,
                                   int64_t dq, int64_t dv, int64_t ks, float scale, const float* uv, int64_t n, float* out, int64_t stride) {
    NS_TRY
    constexpr int WG = 256, MH = 8, MK = 9, MU = (MK + 1) * (MK + 1);
    if (n <= 0) return 0;
    if (heads > MH || ks > MK || ks % 2 == 0 || h < ks || w < ks || O % h != 0 || O % w != 0)
        return ns_fail("ns_model3d_trellis2_naf_sample: up to 8 heads, an odd window up to 9 inside the grid, a map a multiple of it");
    if (stride < heads * dv) return ns_fail("ns_model3d_trellis2_naf_sample: a stride under the channels");
    const int64_t dy = O / h, dx = O / w, K2 = ks * ks, U = (ks + 1) * (ks + 1);
    g->q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> wl(sycl::range<1>(4 * MH * MK * MK), cgh);
        sycl::local_accessor<float, 1> tl(sycl::range<1>(MH * MU), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) n * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
            const int64_t p = (int64_t) it.get_group(0);
            const int l = (int) it.get_local_id(0);
            // the bilinear corners of grid_sample (align_corners=False, border: the coordinate clipped to the map)
            const float fx = sycl::clamp(((uv[2 * p] + 1.f) * (float) O - 1.f) * 0.5f, 0.f, (float) (O - 1));
            const float fy = sycl::clamp(((uv[2 * p + 1] + 1.f) * (float) O - 1.f) * 0.5f, 0.f, (float) (O - 1));
            const float x0f = sycl::floor(fx), y0f = sycl::floor(fy);
            const int64_t x0 = (int64_t) x0f, y0 = (int64_t) y0f;
            const float lx = fx - x0f, ly = fy - y0f;
            int64_t ci[4], cj[4], ca[4], cb[4];
            float cw[4];
            int64_t amin = h, bmin = w;
            for (int c = 0; c < 4; ++c) {
                ci[c] = y0 + (c >> 1);
                cj[c] = x0 + (c & 1);
                cw[c] = ((c >> 1) ? ly : 1.f - ly) * ((c & 1) ? lx : 1.f - lx);
                if (ci[c] >= O || cj[c] >= O) cw[c] = 0.f;
                ci[c] = sycl::min(ci[c], O - 1);
                cj[c] = sycl::min(cj[c], O - 1);
                // NATTEN's window: centred on the query's low-res cell, shifted to stay inside the grid
                ca[c] = sycl::clamp(ci[c] / dy - ks / 2, (int64_t) 0, h - ks);
                cb[c] = sycl::clamp(cj[c] / dx - ks / 2, (int64_t) 0, w - ks);
                if (cw[c] != 0.f) {
                    amin = sycl::min(amin, ca[c]);
                    bmin = sycl::min(bmin, cb[c]);
                }
            }
            // the logits: corner x head x window cell
            const int64_t tasks = 4 * heads * K2;
            for (int64_t t = l; t < tasks; t += WG) {
                const int64_t c = t / (heads * K2), hh = (t / K2) % heads, s = t % K2;
                float acc = 0.f;
                if (cw[c] != 0.f) {
                    const float* qr = q + (ci[c] * O + cj[c]) * heads * dq + hh * dq;
                    const float* kr = k + ((ca[c] + s / ks) * w + cb[c] + s % ks) * heads * dq + hh * dq;
                    for (int64_t e = 0; e < dq; ++e) acc += qr[e] * kr[e];
                }
                wl[t] = acc * scale;
            }
            sycl::group_barrier(it.get_group());
            // softmax over each window, times the corner's bilinear weight
            if (l < 4 * heads) {
                const int c = l / (int) heads;
                float* r = &wl[l * K2];
                if (cw[c] == 0.f) {
                    for (int64_t s = 0; s < K2; ++s) r[s] = 0.f;
                } else {
                    float m = r[0];
                    for (int64_t s = 1; s < K2; ++s) m = sycl::max(m, r[s]);
                    float z = 0.f;
                    for (int64_t s = 0; s < K2; ++s) {
                        r[s] = sycl::exp(r[s] - m);
                        z += r[s];
                    }
                    const float f = cw[c] / z;
                    for (int64_t s = 0; s < K2; ++s) r[s] *= f;
                }
            }
            sycl::group_barrier(it.get_group());
            // each head's weight on the cells of the corners' windows together ((ks + 1)^2 from (amin, bmin))
            for (int64_t t = l; t < heads * U; t += WG) {
                const int64_t hh = t / U, u = t % U, a = amin + u / (ks + 1), b = bmin + u % (ks + 1);
                float s = 0.f;
                for (int c = 0; c < 4; ++c) {
                    const int64_t ra = a - ca[c], rb = b - cb[c];
                    if (ra >= 0 && ra < ks && rb >= 0 && rb < ks) s += wl[(c * heads + hh) * K2 + ra * ks + rb];
                }
                tl[t] = s;
            }
            sycl::group_barrier(it.get_group());
            // the values: each channel the weighted sum of its head's cells
            for (int64_t ch = l; ch < heads * dv; ch += WG) {
                const int64_t hh = ch / dv;
                float acc = 0.f;
                for (int64_t u = 0; u < U; ++u) {
                    const float wt = tl[hh * U + u];
                    const int64_t a = amin + u / (ks + 1), b = bmin + u % (ks + 1);
                    if (wt != 0.f && a < h && b < w) acc += wt * v[(a * w + b) * heads * dv + ch];
                }
                out[p * stride + ch] = acc;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_relu(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { x[id[0]] = sycl::fmax(x[id[0]], 0.f); });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_space2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out) {
    NS_TRY
    if (H * W * C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (4 * H * W * C)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0], c = t % C, p = t / C, X = p % (2 * W), Y = p / (2 * W);
        out[t] = x[(((Y / 2) * W + X / 2) * 4 + (Y % 2) * 2 + X % 2) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_model3d_trellis2_up2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out) {
    NS_TRY
    if (H * W * C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (4 * H * W * C)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0], c = t % C, p = t / C, X = p % (2 * W), Y = p / (2 * W);
        // bilinear, align_corners=False: the source (d + 0.5) / 2 - 0.5, clipped at 0
        const float sy = sycl::fmax(((float) Y + 0.5f) * 0.5f - 0.5f, 0.f), sx = sycl::fmax(((float) X + 0.5f) * 0.5f - 0.5f, 0.f);
        const int64_t y0 = (int64_t) sy, x0 = (int64_t) sx, y1 = sycl::min(y0 + 1, H - 1), x1 = sycl::min(x0 + 1, W - 1);
        const float ly = sy - (float) y0, lx = sx - (float) x0;
        out[t] = (1.f - ly) * ((1.f - lx) * x[(y0 * W + x0) * C + c] + lx * x[(y0 * W + x1) * C + c])
               + ly * ((1.f - lx) * x[(y1 * W + x0) * C + c] + lx * x[(y1 * W + x1) * C + c]);
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
