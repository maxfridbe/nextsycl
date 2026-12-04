// spk.cpp: the speaker encoders' kernels (spk.h, ns_audio_spk_*), shared by the speech engines whose encoder runs on the
// card (CAM++: FireRedTTS3, Ming-3.0-tts; ECAPA-TDNN: Qwen3-TTS, Sophon): float32 direct convolutions that carry their
// batch norms (folded into the weights and a bias; a norm before the convolution as a per-input-channel scale / shift /
// ReLU read with the input), zero or reflect padding, the context-aware masking's pooled context, the statistics poolings,
// and the squeeze-excitation and attention-pooling pieces of ECAPA. A work-item makes one output position's COB output
// channels, so the input is read once for COB channels and the weights, stored [ci][tap][co], are read as vectors that
// every lane shares. (CAM++'s ops are FireRedTTS3's, moved here unchanged; no existing shared kernel is touched.)
#include "ns.h"
#include "ns_internal.hpp"
#include "spk.h"

#include <sycl/sycl.hpp>
#include <cmath>

namespace {
constexpr int WGS = 64;

// output channels a work-item: 16 when that still leaves enough work-items, else fewer
int cob_for(int64_t co, int64_t positions, int64_t need = 8192) {
    for (int c : {16, 8}) {
        if (co % c == 0 && (co / c) * positions >= need) return c;
    }
    return 4;
}

// A work-group of 64 is P = 8 output positions by KS = 8 shares of the input channels (channel c to share c % KS); the
// shares' sums are merged through local memory by the share 0 lanes. The long sums (ci of hundreds) over few positions
// would leave the card's lanes idle otherwise.
constexpr int P = 8, KS = 8;

template <int COB>
void conv1d(sycl::queue& q, const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
            const float* pre, const float* bias, const float* gate, int act, int reflect, float* out, int64_t lo) {
    const int64_t cg = co / COB, n = cg * lo;
    const int64_t groups = (n + P - 1) / P;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) WGS * COB), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) groups * WGS), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
            const int li = (int) it.get_local_id(0), p = li % P, ks = li / P;
            const int64_t id = (int64_t) it.get_group(0) * P + p;
            const bool valid = id < n;
            const int64_t t = valid ? id % lo : 0, g = valid ? id / lo : 0;
            float acc[COB];
#pragma unroll
            for (int j = 0; j < COB; ++j) acc[j] = (valid && ks == 0 && bias) ? bias[g * COB + j] : 0.0f;
            if (valid) {
                for (int64_t c = ks; c < ci; c += KS) {
                    float ps = 1.0f, ph = 0.0f;
                    if (pre) {
                        ps = pre[c];
                        ph = pre[ci + c];
                    }
                    for (int64_t kk = 0; kk < k; ++kk) {
                        int64_t s = t * stride + kk * dil - pad;
                        if (reflect) {
                            // torch's "reflect" (no edge repeat; l > pad)
                            if (s < 0) s = -s;
                            if (s >= l) s = 2 * (l - 1) - s;
                        }
                        if (s < 0 || s >= l) continue;
                        float v = x[c * l + s];
                        if (pre) v = sycl::fmax(v * ps + ph, 0.0f);
                        const float* wp = w + (c * k + kk) * co + g * COB;
#pragma unroll
                        for (int j = 0; j < COB; j += 4) {
                            const sycl::vec<float, 4> w4 = *reinterpret_cast<const sycl::vec<float, 4>*>(wp + j);
                            acc[j] += w4[0] * v;
                            acc[j + 1] += w4[1] * v;
                            acc[j + 2] += w4[2] * v;
                            acc[j + 3] += w4[3] * v;
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < COB; ++j) red[li * COB + j] = acc[j];
            sycl::group_barrier(it.get_group());
            if (ks != 0 || !valid) return;
#pragma unroll
            for (int s2 = 1; s2 < KS; ++s2) {
#pragma unroll
                for (int j = 0; j < COB; ++j) acc[j] += red[(s2 * P + p) * COB + j];
            }
#pragma unroll
            for (int j = 0; j < COB; ++j) {
                const int64_t o = (g * COB + j) * lo + t;
                float v = acc[j];
                if (gate) v = gate[o] / (1.0f + sycl::exp(-v));
                if (act == 1) v = sycl::fmax(v, 0.0f);
                if (act == 2) v = sycl::tanh(v);
                if (act == 3) v = sycl::tanh(sycl::fmax(v, 0.0f));
                out[o] = v;
            }
        });
    });
}

// x [ci, f, t] -> out [co, fo, t]: (kf x kt) taps, padding (kf - 1) / 2 both ways, the stride over the frequency; w [ci][kf][kt][co]
template <int COB>
void conv2d(sycl::queue& q, const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
            const float* bias, const float* res, int relu, float* out, int64_t fo) {
    const int64_t cg = co / COB, plane = fo * t, n = cg * plane;
    const int64_t total = (n + WGS - 1) / WGS * WGS;
    const int64_t pad = (kf - 1) / 2;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) total), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t id = it.get_global_id(0);
        if (id >= n) return;
        const int64_t tt = id % t, fi = (id / t) % fo, g = id / plane;
        float acc[COB];
#pragma unroll
        for (int j = 0; j < COB; ++j) acc[j] = bias ? bias[g * COB + j] : 0.0f;
        for (int64_t c = 0; c < ci; ++c) {
            for (int64_t a = 0; a < kf; ++a) {
                const int64_t src = fi * stride + a - pad;
                if (src < 0 || src >= f) continue;
                const float* xr = x + (c * f + src) * t;
                for (int64_t b = 0; b < kt; ++b) {
                    const int64_t s = tt + b - pad;
                    if (s < 0 || s >= t) continue;
                    const float v = xr[s];
                    const float* wp = w + ((c * kf + a) * kt + b) * co + g * COB;
#pragma unroll
                    for (int j = 0; j < COB; j += 4) {
                        const sycl::vec<float, 4> w4 = *reinterpret_cast<const sycl::vec<float, 4>*>(wp + j);
                        acc[j] += w4[0] * v;
                        acc[j + 1] += w4[1] * v;
                        acc[j + 2] += w4[2] * v;
                        acc[j + 3] += w4[3] * v;
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < COB; ++j) {
            const int64_t o = (g * COB + j) * plane + fi * t + tt;
            float v = acc[j];
            if (res) v += res[o];
            if (relu) v = sycl::fmax(v, 0.0f);
            out[o] = v;
        }
    });
}
}  // namespace

extern "C" {

int ns_audio_spk_supported(int64_t co) {
    return co > 0 && co % 4 == 0;
}

int ns_audio_spk_conv1d(ns_gpu* g, const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
                     const float* pre, const float* bias, const float* gate, int act, int reflect, float* out) {
    NS_TRY
    if (l <= 0 || ci <= 0) return 0;
    if (!ns_audio_spk_supported(co)) return ns_fail("ns_audio_spk_conv1d: output channels a multiple of 4");
    const int64_t lo = (l + 2 * pad - dil * (k - 1) - 1) / stride + 1;
    if (lo <= 0) return 0;
    switch (cob_for(co, lo, 2048)) {
        case 16: conv1d<16>(g->q, x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo); break;
        case 8: conv1d<8>(g->q, x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo); break;
        default: conv1d<4>(g->q, x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo); break;
    }
    return 0;
    NS_CATCH
}

int ns_audio_spk_conv2d(ns_gpu* g, const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
                     const float* bias, const float* res, int relu, float* out) {
    NS_TRY
    if (t <= 0 || f <= 0 || ci <= 0) return 0;
    if (!ns_audio_spk_supported(co)) return ns_fail("ns_audio_spk_conv2d: output channels a multiple of 4");
    const int64_t pad = (kf - 1) / 2, fo = (f + 2 * pad - kf) / stride + 1;
    switch (cob_for(co, fo * t)) {
        case 16: conv2d<16>(g->q, x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo); break;
        case 8: conv2d<8>(g->q, x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo); break;
        default: conv2d<4>(g->q, x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo); break;
    }
    return 0;
    NS_CATCH
}

int ns_audio_spk_ctx(ns_gpu* g, const float* m, int64_t c, int64_t l, int64_t seg, float* out) {
    NS_TRY
    if (c <= 0 || l <= 0) return 0;
    // a channel's context: the mean over time plus the mean of each `seg`-frame segment, repeated over the segment; a
    // work-group of 64 a channel (the sums strided over its lanes, merged by group reductions)
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) c * WGS), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t ch = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        const float* row = m + ch * l;
        float sum = 0.0f;
        for (int64_t i = li; i < l; i += WGS) sum += row[i];
        const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / (float) l;
        for (int64_t a0 = 0; a0 < l; a0 += seg) {
            const int64_t a1 = sycl::min(a0 + seg, l);
            float s = 0.0f;
            for (int64_t i = a0 + li; i < a1; i += WGS) s += row[i];
            const float v = mean + sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) (a1 - a0);
            for (int64_t i = a0 + li; i < a1; i += WGS) out[ch * l + i] = v;
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_spk_stats(ns_gpu* g, const float* x, int64_t c, int64_t l, const float* pre, float* out) {
    NS_TRY
    if (c <= 0 || l <= 0) return 0;
    const int64_t total = (c + WGS - 1) / WGS * WGS;
    // each channel's mean and unbiased standard deviation over time of relu(x * scale + shift)
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) total), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t ch = it.get_global_id(0);
        if (ch >= c) return;
        const float s = pre[ch], h = pre[c + ch];
        const float* row = x + ch * l;
        float sum = 0.0f;
        for (int64_t i = 0; i < l; ++i) sum += sycl::fmax(row[i] * s + h, 0.0f);
        const float mean = sum / (float) l;
        float v = 0.0f;
        for (int64_t i = 0; i < l; ++i) {
            const float d = sycl::fmax(row[i] * s + h, 0.0f) - mean;
            v += d * d;
        }
        out[ch] = mean;
        out[c + ch] = sycl::sqrt(v / sycl::fmax((float) l - 1.0f, 1.0f));
    });
    return 0;
    NS_CATCH
}

int ns_audio_spk_add(ns_gpu* g, const float* a, const float* b, int64_t n, float* out) {
    NS_TRY
    if (n <= 0) return 0;
    const int64_t total = (n + WGS - 1) / WGS * WGS;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) total), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i < n) out[i] = b ? a[i] + b[i] : a[i];
    });
    return 0;
    NS_CATCH
}

int ns_audio_spk_se_res(ns_gpu* g, const float* h, const float* s, const float* x, int64_t c, int64_t l, float* out) {
    NS_TRY
    if (c <= 0 || l <= 0) return 0;
    const int64_t n = c * l, total = (n + WGS - 1) / WGS * WGS;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) total), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i >= n) return;
        const float gate = 1.0f / (1.0f + sycl::exp(-s[i / l]));
        out[i] = h[i] * gate + x[i];
    });
    return 0;
    NS_CATCH
}

int ns_audio_spk_tmean(ns_gpu* g, const float* x, int64_t c, int64_t l, float* out) {
    NS_TRY
    if (c <= 0 || l <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) c * WGS), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t ch = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        const float* row = x + ch * l;
        float sum = 0.0f;
        for (int64_t i = li; i < l; i += WGS) sum += row[i];
        const float s = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (li == 0) out[ch] = s / (float) l;
    });
    return 0;
    NS_CATCH
}

int ns_audio_spk_softmax(ns_gpu* g, float* x, int64_t c, int64_t l) {
    NS_TRY
    if (c <= 0 || l <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) c * WGS), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t ch = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        float* row = x + ch * l;
        float mx = -3.0e38f;
        for (int64_t i = li; i < l; i += WGS) mx = sycl::fmax(mx, row[i]);
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        float sum = 0.0f;
        for (int64_t i = li; i < l; i += WGS) {
            const float e = sycl::exp(row[i] - mx);
            row[i] = e;
            sum += e;
        }
        const float tot = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (int64_t i = li; i < l; i += WGS) row[i] /= tot;
    });
    return 0;
    NS_CATCH
}

int ns_audio_spk_wstats(ns_gpu* g, const float* x, const float* a, int64_t c, int64_t l, float* out) {
    NS_TRY
    if (c <= 0 || l <= 0) return 0;
    // out[ch] = sum_i w_i x_i, out[c + ch] = sqrt(max(sum_i w_i (x_i - mean)^2, 1e-12)); w_i = a[ch, i], or 1 / l without `a`
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) c * WGS), sycl::range<1>(WGS)), [=](sycl::nd_item<1> it) {
        const int64_t ch = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        const float* row = x + ch * l;
        const float* wr = a ? a + ch * l : nullptr;
        const float uni = 1.0f / (float) l;
        float s = 0.0f;
        for (int64_t i = li; i < l; i += WGS) s += (wr ? wr[i] : uni) * row[i];
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        float v = 0.0f;
        for (int64_t i = li; i < l; i += WGS) {
            const float d = row[i] - mean;
            v += (wr ? wr[i] : uni) * d * d;
        }
        const float var = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
        if (li == 0) {
            out[ch] = mean;
            out[c + ch] = sycl::sqrt(sycl::fmax(var, 1e-12f));
        }
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
