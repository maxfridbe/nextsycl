// Direct3D denoiser products. Adapted from kernels/diffusion/nsd.cpp (nsd_linear)
// and kernels/video/hunyuanvideo15/mm.cpp at d11c67da. Split reductions in a
// different order can change a whole prediction after 22 residual blocks.
#include "direct3d.h"
#include "ns_internal.hpp"
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <algorithm>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace {
using dnnl::memory;
using Key = std::tuple<int64_t, int64_t, int64_t, int, bool>;

// Owned by one Rust context. The stream uses its in-order SYCL queue.
struct Products {
    dnnl::engine engine;
    dnnl::stream stream;
    std::map<Key, dnnl::matmul> cache;
    explicit Products(ns_gpu* g)
        : engine(dnnl::sycl_interop::make_engine(g->dev, g->ctx)),
          stream(dnnl::sycl_interop::make_stream(engine, g->q)) {}

    memory bind(const memory::desc& md, const void* p) const {
        return dnnl::sycl_interop::make_memory(md, engine, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(p));
    }
};
}

extern "C" int ns_model3d_direct3d_products(ns_gpu* g, void** out) {
    NS_TRY
    if (!g || !out) return ns_fail("direct3d products");
    *out = new Products(g);
    return 0;
    NS_CATCH
}

extern "C" int ns_model3d_direct3d_release(void* ctx) {
    NS_TRY
    std::unique_ptr<Products> p(static_cast<Products*>(ctx));
    if (p) p->stream.wait();
    return 0;
    NS_CATCH
}

extern "C" int ns_model3d_direct3d_linear(void* ctx, const void* x, int dt, int64_t m, int64_t k,
                                         const void* w, int64_t n, const float* bias, void* out) {
    NS_TRY
    if (!ctx || !x || !w || !out || (dt != 1 && dt != 2) || m <= 0 || k <= 0 || n <= 0)
        return ns_fail("direct3d linear");
    auto& p = *static_cast<Products*>(ctx);
    const auto type = dt == 1 ? memory::data_type::f16 : memory::data_type::bf16;
    const memory::desc weights({k, n}, type, memory::format_tag::ba);
    const memory::desc column({1, n}, memory::data_type::f32, memory::format_tag::ab);
    constexpr int64_t chunk = 8192;
    for (int64_t start = 0; start < m; start += chunk) {
        const int64_t rows = std::min(chunk, m - start);
        const memory::desc src({rows, k}, type, memory::format_tag::ab);
        const memory::desc dst({rows, n}, type, memory::format_tag::ab);
        const Key key{rows, k, n, dt, bias != nullptr};
        auto it = p.cache.find(key);
        if (it == p.cache.end()) {
            if (p.cache.size() >= 64) {
                p.stream.wait();
                p.cache.clear();
            }
            dnnl::primitive_attr attr;
            attr.set_deterministic(true);
            if (bias) {
                dnnl::post_ops ops;
                ops.append_binary(dnnl::algorithm::binary_add, column);
                attr.set_post_ops(ops);
            }
            dnnl::matmul::primitive_desc pd(p.engine, src, weights, dst, attr);
            it = p.cache.emplace(key, dnnl::matmul(pd)).first;
        }
        std::unordered_map<int, memory> args{
            {DNNL_ARG_SRC, p.bind(src, static_cast<const uint16_t*>(x) + start * k)},
            {DNNL_ARG_WEIGHTS, p.bind(weights, w)},
            {DNNL_ARG_DST, p.bind(dst, static_cast<uint16_t*>(out) + start * n)}};
        if (bias) args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, p.bind(column, bias));
        it->second.execute(p.stream, args);
    }
    return 0;
    NS_CATCH
}
