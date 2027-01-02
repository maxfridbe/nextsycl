// dnn.hpp: the RMBG-3.0 silo's oneDNN products (q8.cpp, text.cpp): an engine and a stream on the GPU's own queue, a
// matmul a shape kept for the next call, one scratchpad.
#pragma once
#include "ns.h"
#include "ns_internal.hpp"

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rmbg3 {
using dnnl::memory;
using tag = memory::format_tag;
constexpr size_t MAX_PRIMS = 128;

struct Prim {
    dnnl::matmul p;
    memory::desc scratch;
};

struct Dnn {
    dnnl::engine eng;
    dnnl::stream st;
    std::map<std::vector<int64_t>, Prim> prims;
    void* scratch = nullptr;
    size_t scratch_cap = 0;
};

inline Dnn& dnn(ns_gpu* g) {
    static std::mutex mu;
    static std::map<ns_gpu*, std::unique_ptr<Dnn>> ctxs;
    std::lock_guard<std::mutex> l(mu);
    auto& d = ctxs[g];
    if (!d) {
        d = std::make_unique<Dnn>();
        d->eng = dnnl::sycl_interop::make_engine(g->dev, g->ctx);
        d->st = dnnl::sycl_interop::make_stream(d->eng, g->q);
    }
    return *d;
}

inline memory mem(const memory::desc& md, const dnnl::engine& eng, const void* p) {
    return dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(p));
}

// the matmul of `key`, made on its first call
inline Prim& prim(Dnn& d, const std::vector<int64_t>& key, const memory::desc& src, const memory::desc& wei, const memory::desc& dst, dnnl::primitive_attr attr) {
    auto it = d.prims.find(key);
    if (it != d.prims.end()) return it->second;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    auto pd = dnnl::matmul::primitive_desc(d.eng, src, wei, dst, attr);
    if (d.prims.size() >= MAX_PRIMS) {
        d.st.wait();
        d.prims.clear();
    }
    return d.prims.emplace(key, Prim{dnnl::matmul(pd), pd.scratchpad_desc()}).first->second;
}

// 0, or -1 with the reason when the card has no room for the scratchpad
inline int run(ns_gpu* g, Dnn& d, Prim& p, std::unordered_map<int, memory> args) {
    const size_t need = p.scratch.get_size();
    if (need > d.scratch_cap) {
        d.st.wait();
        if (d.scratch) sycl::free(d.scratch, g->q);
        d.scratch = sycl::malloc_device(need, g->q);
        d.scratch_cap = d.scratch ? need : 0;
        if (!d.scratch) return ns_fail("rmbg3 silo: no scratchpad of " + std::to_string(need >> 20) + " MiB");
    }
    if (need) args.insert({DNNL_ARG_SCRATCHPAD, mem(p.scratch, d.eng, d.scratch)});
    p.p.execute(d.st, args);
    return 0;
}
}  // namespace rmbg3
