// dtsm.cpp: dots.tts's silo, the flow head's products on oneDNN (dtss.h): half rows by half weights, the result written as
// float32 or half straight from the matrix engine's accumulators, the bias and an optional GELU applied there. The shared
// nsd_linear multiplies within one type and converts the result in a second launch (so a half product's float32 result
// was rounded to half first); a flow evaluation has 66 products, so 66 launches and the rounding go. Started from
// nsd_linear (copied, then changed: rule 6).
#include "ns.h"
#include "ns_internal.hpp"
#include "dtss.h"

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace {
using dnnl::memory;

struct Dnn {
    dnnl::engine eng;
    dnnl::stream st;
    // (M, K, N, output half, biased, GELU) -> the primitive
    std::map<std::tuple<int64_t, int64_t, int64_t, int, int, int>, dnnl::matmul> prims;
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

memory mem(const memory::desc& md, const dnnl::engine& eng, const void* p) {
    return dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(p));
}
}  // namespace

extern "C" {

int ns_dtss_linear(ns_gpu* g, const void* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, void* out, int out_half, int gelu) {
    NS_TRY
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    Dnn& d = dnn(g);
    const auto odt = out_half ? memory::data_type::f16 : memory::data_type::f32;
    memory::desc smd({M, K}, memory::data_type::f16, memory::format_tag::ab);
    memory::desc wmd({K, N}, memory::data_type::f16, memory::format_tag::ba);   // the [N, K] buffer, read transposed
    memory::desc dmd({M, N}, odt, memory::format_tag::ab);
    memory::desc col_md({1, N}, memory::data_type::f32, memory::format_tag::ab);
    auto key = std::make_tuple(M, K, N, out_half, bias ? 1 : 0, gelu);
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        dnnl::primitive_attr attr;
        // a deterministic kernel (no split-K atomics): the same request gives the same speech (NS_DTS_DNN_DET=0: oneDNN's choice)
        static const bool det = !(std::getenv("NS_DTS_DNN_DET") && std::getenv("NS_DTS_DNN_DET")[0] == '0');
        attr.set_deterministic(det);
        dnnl::post_ops po;
        if (bias) po.append_binary(dnnl::algorithm::binary_add, col_md);
        if (gelu) po.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.0f, 0.0f);
        attr.set_post_ops(po);
        if (d.prims.size() >= 64) d.prims.clear();
        it = d.prims.emplace(key, dnnl::matmul(dnnl::matmul::primitive_desc(d.eng, smd, wmd, dmd, attr))).first;
    }
    std::unordered_map<int, memory> args{{DNNL_ARG_SRC, mem(smd, d.eng, x)}, {DNNL_ARG_WEIGHTS, mem(wmd, d.eng, w)}, {DNNL_ARG_DST, mem(dmd, d.eng, out)}};
    if (bias) args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, mem(col_md, d.eng, bias)});
    it->second.execute(d.st, args);
    return 0;
    NS_CATCH
}

}  // extern "C"
