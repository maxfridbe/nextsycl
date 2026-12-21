// silo.cpp: Cosmos3-Nano's silo (silo.h) - oneDNN on the GPU's own queue: the weight-only int8 product (the matrix
// read as int8 and widened inside the product: HunyuanVideo-1.5's silo scheme with one float32 scale a row) and the
// sound decoder's 1-D convolutions on oneDNN's direct convolution (the shared nsd_conv1d is a loop a value: 15.6 s of
// a 5 s clip's sound on the B65). Primitives are made once a shape and kept, per GPU.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <map>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <vector>

namespace {
using dnnl::memory;
using dt = memory::data_type;

struct Dnn {
    dnnl::engine eng;
    dnnl::stream st;
    std::map<std::vector<int64_t>, dnnl::primitive> prims;
};

std::mutex mu;
std::map<ns_gpu*, std::unique_ptr<Dnn>> ctxs;

Dnn& dnn(ns_gpu* g) {
    std::lock_guard<std::mutex> l(mu);
    auto& d = ctxs[g];
    if (!d) {
        d = std::make_unique<Dnn>();
        d->eng = dnnl::sycl_interop::make_engine(g->dev, g->ctx);
        d->st = dnnl::sycl_interop::make_stream(d->eng, g->q);
    }
    return *d;
}

memory usm(const memory::desc& md, const dnnl::engine& eng, const void* p) {
    return dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(p));
}
}  // namespace

extern "C" {

int ns_video_c3_silo_supported(ns_gpu* g) {
    try {
        (void) dnn(g);
        return 1;
    } catch (...) {
        return 0;
    }
}

int ns_video_c3_silo_linear_w8(ns_gpu* g, const void* x, int64_t M, int64_t K, const int8_t* w, const float* scale, int64_t N, void* out,
                               int out_dt) {
    NS_TRY
    if (M <= 0) return 0;
    Dnn& d = dnn(g);
    const dt odt = out_dt == 0 ? dt::f32 : dt::f16;
    memory::desc src({M, K}, dt::f16, memory::format_tag::ab);
    memory::desc wei({K, N}, dt::s8, memory::dims{1, K});
    memory::desc dst({M, N}, odt, memory::format_tag::ab);
    memory::desc sc({N}, dt::f32, memory::format_tag::a);
    const std::vector<int64_t> key{0, M, K, N, out_dt};
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        dnnl::primitive_attr attr;
        attr.set_deterministic(true);
        // one scale a column of the [K, N] matrix (a row of ours)
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
        attr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);
        auto pd = dnnl::matmul::primitive_desc(d.eng, src, wei, dst, attr);
        it = d.prims.emplace(key, dnnl::matmul(pd)).first;
    }
    it->second.execute(d.st, {{DNNL_ARG_SRC, usm(src, d.eng, x)}, {DNNL_ARG_WEIGHTS, usm(wei, d.eng, w)}, {DNNL_ARG_DST, usm(dst, d.eng, out)},
                              {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, usm(sc, d.eng, scale)}});
    return 0;
    NS_CATCH
}

int ns_video_c3_silo_conv1d(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, const float* bias,
                            int64_t stride, int64_t dil, int64_t pad, float* out) {
    NS_TRY
    const int64_t Lo = (L + 2 * pad - dil * (K - 1) - 1) / stride + 1;
    if (Lo <= 0) return ns_fail("ns_video_c3_silo_conv1d: no output");
    Dnn& d = dnn(g);
    memory::desc smd({1, Ci, L}, dt::f32, memory::format_tag::ncw);
    memory::desc dmd({1, Co, Lo}, dt::f32, memory::format_tag::ncw);
    memory::desc wmd({Co, Ci, K}, dt::f32, memory::format_tag::oiw);
    memory::desc bmd({Co}, dt::f32, memory::format_tag::a);
    const std::vector<int64_t> key{1, Ci, L, Co, K, stride, dil, pad, bias ? 1 : 0};
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        dnnl::primitive_attr attr;
        attr.set_deterministic(true);
        auto pd = dnnl::convolution_forward::primitive_desc(d.eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct, smd, wmd,
                                                            bias ? bmd : memory::desc(), dmd, {stride}, {dil - 1}, {pad}, {pad}, attr);
        it = d.prims.emplace(key, dnnl::convolution_forward(pd)).first;
    }
    std::unordered_map<int, memory> args{{DNNL_ARG_SRC, usm(smd, d.eng, x)}, {DNNL_ARG_WEIGHTS, usm(wmd, d.eng, w)}, {DNNL_ARG_DST, usm(dmd, d.eng, out)}};
    if (bias) args.insert({DNNL_ARG_BIAS, usm(bmd, d.eng, bias)});
    it->second.execute(d.st, args);
    return 0;
    NS_CATCH
}

int ns_video_c3_silo_deconv1d(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, const float* bias,
                              int64_t stride, int64_t pad, int64_t opad, float* out) {
    NS_TRY
    const int64_t Lo = (L - 1) * stride - 2 * pad + K + opad;
    if (Lo <= 0 || opad > pad) return ns_fail("ns_video_c3_silo_deconv1d: no output (or output padding past the padding)");
    Dnn& d = dnn(g);
    memory::desc smd({1, Ci, L}, dt::f32, memory::format_tag::ncw);
    memory::desc dmd({1, Co, Lo}, dt::f32, memory::format_tag::ncw);
    // PyTorch's [Ci, Co, K] as oneDNN's logical (o, i, w) = (Co, Ci, K)
    memory::desc wmd({Co, Ci, K}, dt::f32, memory::dims{K, Co * K, 1});
    memory::desc bmd({Co}, dt::f32, memory::format_tag::a);
    const std::vector<int64_t> key{2, Ci, L, Co, K, stride, pad, opad, bias ? 1 : 0};
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        dnnl::primitive_attr attr;
        attr.set_deterministic(true);
        auto pd = dnnl::deconvolution_forward::primitive_desc(d.eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::deconvolution_direct, smd,
                                                              wmd, bias ? bmd : memory::desc(), dmd, {stride}, {pad}, {pad - opad}, attr);
        it = d.prims.emplace(key, dnnl::deconvolution_forward(pd)).first;
    }
    std::unordered_map<int, memory> args{{DNNL_ARG_SRC, usm(smd, d.eng, x)}, {DNNL_ARG_WEIGHTS, usm(wmd, d.eng, w)}, {DNNL_ARG_DST, usm(dmd, d.eng, out)}};
    if (bias) args.insert({DNNL_ARG_BIAS, usm(bmd, d.eng, bias)});
    it->second.execute(d.st, args);
    return 0;
    NS_CATCH
}

}  // extern "C"
