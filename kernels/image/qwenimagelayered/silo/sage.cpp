// sage.cpp: the Qwen-Image-Layered silo's SageAttention (silo.h), the MiniMax-H3-Image silo's (kernels/image/h3image/silo/sage.cpp)
// copied and changed to read this engine's float32 q | k | v (the engine keeps them in float32 up to the attention: its
// logits reach 4.5e4, docs/ports/qwen-image-layered.md). The kernel is the same int8 prefill the shared nsd_attention calls
// for long sequences (from S = 8192: every request of this model); what is this silo's own are the passes around it. On the
// B70 at 640 px and 4 layers (9,636 tokens, 24 heads of 128) the shared form's attention took 13.7 ms a call (QIL_PROF), this
// silo's 8.0 with its own kernel: preparation 1.3, kernel 6.7 (~169 TFLOPS counted as 4 S^2 D H) (NS_QIL_SILO_PROFILE):
//   k's mean    one work-item a column walking all the rows (3,072 work-items: the card mostly idle) -> each work-item
//               sums a 128-row slice of 8 columns (32-byte loads), the slices added with atomics
//   q, k, v     three launches of an element a work-item -> one launch, a work-group a (tensor, head, 64-row block),
//               32-byte loads, the block's values kept in registers between the max and the quantization
//   the result  half [H, S, D] -> the activations [S, H * D] bfloat16, 16 bytes a work-item
// The arithmetic is the shared form's (the scale m / 127, round half away from zero, clamp to 127, from the same float32
// values); only the order of the mean's sum differs.
//
// The kernel is ARK's from libnextsycl-flash.so (the shared form's) and a pass writing the result as bfloat16. This silo's own
// (tla/sage.cpp -> libnextsycl-qwenimagelayered-tla.so beside this library, the MiniMax-H3-Image silo's copy: the scale folded
// into the exponent, bfloat16 written by the kernel) only with NS_QIL_SAGE_TLA=1: it is 0.5 ms a call faster, but on this
// model's logits it is not as close to the reference (docs/ports/qwen-image-layered.md, Speed).
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace {
constexpr int64_t BLOCK = 64;      // rows a scale (the kernel's scale block)
constexpr int64_t SLICE = 128;     // rows a work-item sums for k's mean
constexpr int WG = 256;

using sage_fn = int (*)(void*, const int8_t*, const int8_t*, const void*, void*, const float*, const float*, int, int64_t, int64_t, int64_t, float);
using err_fn = const char* (*)();

struct Flash {
    sage_fn sage = nullptr;
    err_fn err = nullptr;
    bool tried = false;
};
Flash flash;
std::mutex flash_mu;

// libnextsycl-flash.so as the shared kernels find it: NS_FLASH_LIB (the program's embedded copy), else beside the kind's
// library (this silo is in dist/silo/, the kind's library and flash one level up)
bool load_flash() {
    std::lock_guard<std::mutex> lk(flash_mu);
    if (flash.tried) return flash.sage != nullptr;
    flash.tried = true;
    std::string path;
    if (const char* e = std::getenv("NS_FLASH_LIB"); e && *e) {
        path = e;
    } else {
        Dl_info me;
        if (!dladdr((void*) &load_flash, &me) || !me.dli_fname) return false;
        std::string self = me.dli_fname;
        const size_t slash = self.rfind('/');
        path = (slash == std::string::npos ? std::string(".") : self.substr(0, slash)) + "/../libnextsycl-flash.so";
    }
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return false;
    flash.sage = (sage_fn) dlsym(h, "nsflash_sage_square");
    flash.err = (err_fn) dlsym(h, "nsflash_error");
    if (!flash.sage || !flash.err) flash.sage = nullptr;
    return flash.sage != nullptr;
}

// this silo's sycl-tla kernel (libnextsycl-qwenimagelayered-tla.so beside this library): its own entry and error
using tla_fn = int (*)(void*, const int8_t*, const int8_t*, const void*, void*, const float*, const float*, int, int64_t, int64_t, int64_t, float);
struct Tla {
    tla_fn sage = nullptr;
    err_fn err = nullptr;
    bool tried = false;
};
Tla tla;

bool load_tla() {
    std::lock_guard<std::mutex> lk(flash_mu);
    if (tla.tried) return tla.sage != nullptr;
    tla.tried = true;
    // opt-in (NS_QIL_SAGE_TLA=1): its scale folded into the exponent moves this model's output (logits to 4.5e4) 3.7e-2 from
    // the shared form at 256 px against 1e-2 run to run; ARK's kernel with this silo's passes matches the shared form
    if (const char* e = std::getenv("NS_QIL_SAGE_TLA"); !e || std::strcmp(e, "1") != 0) return false;
    Dl_info me;
    if (!dladdr((void*) &load_tla, &me) || !me.dli_fname) return false;
    std::string self = me.dli_fname;
    const size_t slash = self.rfind('/');
    const std::string path = (slash == std::string::npos ? std::string(".") : self.substr(0, slash)) + "/libnextsycl-qwenimagelayered-tla.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return false;
    tla.sage = (tla_fn) dlsym(h, "ns_image_qil_tla_sage");
    tla.err = (err_fn) dlsym(h, "ns_image_qil_tla_error");
    if (!tla.sage || !tla.err) tla.sage = nullptr;
    return tla.sage != nullptr;
}

// per GPU: the int8 q and k, the scales, the half v, grown to the largest sequence seen; the half result only for ARK's
// kernel (the silo's own writes `out` itself)
struct Buffers {
    int8_t* iq = nullptr;
    int8_t* ik = nullptr;
    float* sc = nullptr;
    sycl::half* hv = nullptr;
    sycl::half* ao = nullptr;
    size_t n = 0, nsc = 0, nao = 0;
};
std::mutex mu;
std::map<ns_gpu*, std::unique_ptr<Buffers>> bufs;

Buffers& buffers(ns_gpu* g, size_t n, size_t nsc, size_t nao) {
    auto& b = bufs[g];
    if (!b) b = std::make_unique<Buffers>();
    if (b->n < n || b->nsc < nsc) {
        g->q.wait();
        sycl::free(b->iq, g->q); sycl::free(b->ik, g->q); sycl::free(b->sc, g->q); sycl::free(b->hv, g->q);
        b->iq = sycl::malloc_device<int8_t>(n, g->q);
        b->ik = sycl::malloc_device<int8_t>(n, g->q);
        b->sc = sycl::malloc_device<float>(nsc, g->q);
        b->hv = sycl::malloc_device<sycl::half>(n, g->q);
        if (!b->iq || !b->ik || !b->sc || !b->hv) {
            b->n = b->nsc = 0;
            throw std::runtime_error("qwen-image-layered silo: the attention's buffers do not fit the card");
        }
        b->n = n;
        b->nsc = nsc;
    }
    if (b->nao < nao) {
        g->q.wait();
        sycl::free(b->ao, g->q);
        b->ao = sycl::malloc_device<sycl::half>(nao, g->q);
        if (!b->ao) {
            b->nao = 0;
            throw std::runtime_error("qwen-image-layered silo: the attention's buffers do not fit the card");
        }
        b->nao = nao;
    }
    return *b;
}

// NS_QIL_SILO_PROFILE: the queue drained after each phase, milliseconds summed per phase, printed every 60 calls (a pass)
constexpr int CALLS = 60;
struct Prof {
    bool on = std::getenv("NS_QIL_SILO_PROFILE") != nullptr && std::strcmp(std::getenv("NS_QIL_SILO_PROFILE"), "0") != 0;
    double ms[4] = {0, 0, 0, 0};
    int calls = 0;
};
Prof prof;

void report(int64_t S, int64_t H, int64_t D, bool own) {
    const double f = 4.0 * (double) S * S * D * H * CALLS;
    std::fprintf(stderr, "qwen-image-layered silo sage (%s), %d calls of %lld tokens: preparation %.0f ms, kernel %.0f ms (%.1f TFLOPS), result %.0f ms\n",
                 own ? "silo kernel" : "ARK kernel", CALLS, (long long) S, prof.ms[0], prof.ms[1], f / prof.ms[1] / 1e9, prof.ms[2]);
    prof.ms[0] = prof.ms[1] = prof.ms[2] = 0;
}

inline uint16_t to_bf(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
}  // namespace

extern "C" {

int ns_image_qil_silo_sage_supported(ns_gpu* g, int64_t S, int64_t H, int64_t D) {
    (void) g;
    if (D != 128 || S < BLOCK || H <= 0 || S > INT32_MAX / D / H) return 0;
    return load_tla() || load_flash() ? 1 : 0;
}

int ns_image_qil_silo_sage(ns_gpu* g, const float* qkv, int64_t S, int64_t H, int64_t D, int64_t stride, void* out) try {
    const bool own = load_tla();
    if (D != 128 || stride % 8 != 0 || (!own && !load_flash())) return ns_fail("qwen-image-layered silo sage: D 128, a row stride of whole 32-byte vectors, a kernel");
    std::lock_guard<std::mutex> lk(mu);
    sycl::queue& q = g->q;
    const int64_t HD = H * D, nb = (S + BLOCK - 1) / BLOCK;
    const size_t n = (size_t) S * HD;
    Buffers& b = buffers(g, n, (size_t) (2 * H * nb + HD), own ? 0 : n);
    int8_t* iq = b.iq;
    int8_t* ik = b.ik;
    float* qs = b.sc;
    float* ks = b.sc + H * nb;
    float* ksum = b.sc + 2 * H * nb;
    sycl::half* hv = b.hv;
    sycl::half* ao = b.ao;
    const float* x = qkv;
    auto clock = std::chrono::steady_clock::now();
    auto lap = [&](int i) {
        if (!prof.on) return;
        q.wait();
        const auto now = std::chrono::steady_clock::now();
        prof.ms[i] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };
    lap(3);   // whatever was queued before: not counted below
    prof.ms[3] = 0;

    // k's column sums: a work-item a (slice of SLICE rows, 8 columns)
    q.memset(ksum, 0, (size_t) HD * sizeof(float));
    const int64_t vecs = HD / 8, slices = (S + SLICE - 1) / SLICE;
    q.parallel_for(sycl::range<2>((size_t) slices, (size_t) vecs), [=](sycl::id<2> id) {
        const int64_t s0 = (int64_t) id[0] * SLICE, s1 = sycl::min<int64_t>(S, s0 + SLICE);
        const int64_t c = (int64_t) id[1] * 8;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t t = s0; t < s1; ++t) {
            const sycl::vec<float, 8> v = *reinterpret_cast<const sycl::vec<float, 8>*>(x + t * stride + HD + c);
            for (int j = 0; j < 8; ++j) acc[j] += v[j];
        }
        for (int j = 0; j < 8; ++j) sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device>(ksum[c + j]).fetch_add(acc[j]);
    });
    // q and k - mean to int8 (a scale a head a 64-row block), v to half [H, S, D]: a work-group a (tensor, head, block),
    // its 64 x 128 values as 1,024 vectors of 8, four a work-item
    const float inv_s = 1.0f / (float) S;
    q.parallel_for(sycl::nd_range<1>((size_t) (3 * H * nb * WG), WG), [=](sycl::nd_item<1> it) {
        const int64_t gid = it.get_group(0);
        const int tensor = (int) (gid / (H * nb));
        const int64_t h = (gid / nb) % H, blk = gid % nb;
        const int64_t r0 = blk * BLOCK, rows = sycl::min<int64_t>(BLOCK, S - r0);
        const int lid = (int) it.get_local_id(0);
        constexpr int PER = (int) (BLOCK * 128 / 8 / WG);   // 4 vectors a work-item
        float vals[PER][8];
        float m = 0.0f;
        for (int k = 0; k < PER; ++k) {
            const int vi = lid + k * WG;
            const int64_t r = r0 + vi / 16, d = (vi % 16) * 8;
            if (vi / 16 >= rows) {
                for (int j = 0; j < 8; ++j) vals[k][j] = 0.0f;
                continue;
            }
            const sycl::vec<float, 8> v = *reinterpret_cast<const sycl::vec<float, 8>*>(x + r * stride + tensor * HD + h * D + d);
            for (int j = 0; j < 8; ++j) {
                float f = v[j];
                if (tensor == 1) f -= ksum[h * D + d + j] * inv_s;
                vals[k][j] = f;
                m = sycl::fmax(m, sycl::fabs(f));
            }
        }
        if (tensor == 2) {
            for (int k = 0; k < PER; ++k) {
                const int vi = lid + k * WG;
                if (vi / 16 >= rows) continue;
                const int64_t r = r0 + vi / 16, d = (vi % 16) * 8;
                sycl::vec<sycl::half, 8> o;
                for (int j = 0; j < 8; ++j) o[j] = (sycl::half) vals[k][j];
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(hv + (h * S + r) * D + d) = o;
            }
            return;
        }
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        const float inv = m > 0.0f ? 127.0f / m : 0.0f;
        int8_t* dst = tensor == 0 ? iq : ik;
        if (lid == 0) (tensor == 0 ? qs : ks)[h * nb + blk] = m / 127.0f;
        for (int k = 0; k < PER; ++k) {
            const int vi = lid + k * WG;
            if (vi / 16 >= rows) continue;
            const int64_t r = r0 + vi / 16, d = (vi % 16) * 8;
            sycl::vec<int8_t, 8> o;
            for (int j = 0; j < 8; ++j) o[j] = (int8_t) sycl::clamp(sycl::round(vals[k][j] * inv), -127.0f, 127.0f);
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(dst + (h * S + r) * D + d) = o;
        }
    });
    lap(0);
    if (own) {
        // the silo's kernel: the result straight into `out`
        if (tla.sage(&q, iq, ik, hv, out, qs, ks, (int) BLOCK, S, H, D, 1.0f / std::sqrt((float) D)) != 0) return ns_fail(tla.err());
        lap(1);
        lap(2);
        if (prof.on && ++prof.calls % CALLS == 0) report(S, H, D, true);
        return 0;
    }
    if (flash.sage(&q, iq, ik, hv, ao, qs, ks, (int) BLOCK, S, H, D, 1.0f / std::sqrt((float) D)) != 0) return ns_fail(flash.err());
    lap(1);
    // the result [H, S, D] half -> [S, H * D] bfloat16, 8 values a work-item
    uint16_t* o = static_cast<uint16_t*>(out);
    q.parallel_for(sycl::range<2>((size_t) S, (size_t) (HD / 8)), [=](sycl::id<2> id) {
        const int64_t s = id[0], c = (int64_t) id[1] * 8, h = c / D, d = c % D;
        const sycl::vec<sycl::half, 8> v = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(ao + (h * S + s) * D + d);
        sycl::vec<uint16_t, 8> w;
        for (int j = 0; j < 8; ++j) w[j] = to_bf((float) v[j]);
        *reinterpret_cast<sycl::vec<uint16_t, 8>*>(o + s * HD + c) = w;
    });
    lap(2);
    if (prof.on && ++prof.calls % CALLS == 0) report(S, H, D, false);
    return 0;
} catch (const std::exception& e) {
    return ns_fail(std::string("qwen-image-layered silo sage: ") + e.what());
}

}  // extern "C"
