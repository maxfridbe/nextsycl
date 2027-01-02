// q8.cpp: the RMBG-3.0 silo's int8 products (silo.h). The shared nsd_int8_linear reads its input from memory, rotates and
// quantizes it an element at a time, writes it and multiplies; the pass before it (a norm, the gated activation) has the
// same row in registers and writes it as half. Here that pass rotates and quantizes the row itself: the half copy is
// neither written nor read, and the values move 16 to a lane. The arithmetic is the shared one's (kernels/diffusion/
// nsd.cpp, rotate_quantize), from float32 values that were not rounded to half first.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using half = sycl::half;
using f4 = sycl::vec<float, 4>;
using h8 = sycl::vec<half, 8>;
using b16 = sycl::vec<int8_t, 16>;

// a work-group a row: a sub-group of 16 lanes to each group of 256 values (KG of them to one for a row of more than
// 4,096), lane l holding the values 16 l .. 16 l + 15 of it; as many sub-groups as the row needs, none idle
constexpr int SG = 16, NSG = 16, GROUP = 256, PER = 16;

inline sycl::nd_range<1> rows(int64_t M, int64_t subs) { return sycl::nd_range<1>((size_t) (M * subs * SG), (size_t) (subs * SG)); }

// The group's 256 values times H = h4 (x) h4 (x) h4 (x) h4 / 16, a factor a base-4 digit of the index: the two low digits
// inside the lanes, the two high ones across them. For one digit, h4 gives y_a = (x_0 + x_1 + x_2 + x_3) - 2 x_(3 - a)
inline void rotate(const sycl::sub_group& sg, float* v) {
#pragma unroll
    for (int d = 1; d <= 4; d *= 4) {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            if ((i / d) % 4 != 0) continue;
            const float a0 = v[i], a1 = v[i + d], a2 = v[i + 2 * d], a3 = v[i + 3 * d];
            const float t = a0 + a1 + a2 + a3;
            v[i] = t - 2.0f * a3;
            v[i + d] = t - 2.0f * a2;
            v[i + 2 * d] = t - 2.0f * a1;
            v[i + 3 * d] = t - 2.0f * a0;
        }
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        float a = v[i];
#pragma unroll
        for (int s = 0; s <= 2; s += 2) {
            const float t2 = a + sycl::permute_group_by_xor(sg, a, 1 << s);
            const float t = t2 + sycl::permute_group_by_xor(sg, t2, 2 << s);
            a = t - 2.0f * sycl::permute_group_by_xor(sg, a, 3 << s);
        }
        v[i] = a * (1.0f / 16.0f);
    }
}

inline float top(const float* v) {
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) m = sycl::fmax(m, sycl::fabs(v[i]));
    return m;
}

inline void load16(const float* p, float* v) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const f4 x = *(const f4*) (p + 4 * k);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[4 * k + e] = x[e];
    }
}

inline void store16(float* p, const float* v) {
#pragma unroll
    for (int k = 0; k < 4; ++k) *(f4*) (p + 4 * k) = f4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
}

inline void load16(const half* p, float* v) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const h8 x = *(const h8*) (p + 8 * k);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[8 * k + e] = (float) x[e];
    }
}

inline void put(int8_t* p, const float* v, float scale) {
    const float inv = 1.0f / scale;  // (a product a value: a division each took as long as the rotation)
    b16 o;
#pragma unroll
    for (int i = 0; i < PER; ++i) o[i] = (int8_t) sycl::clamp(sycl::rint(v[i] * inv), -128.0f, 127.0f);
    *(b16*) p = o;
}

inline float step(float m) { return sycl::fmax(m / 127.0f, 1e-30f); }

// Rows of up to KG x 4,096 values, rotated and quantized; `load`: 16 values of a row from an index on
template <int KG, class Load> void quantize(sycl::queue& q, int64_t M, int64_t K, int8_t* out, float* rs, Load load) {
    const int64_t groups = K / GROUP, subs = (groups + KG - 1) / KG;
    q.parallel_for(rows(M, subs), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_id()[0], s = (int) sg.get_group_id()[0];
        const int64_t r = it.get_group(0);
        float v[KG][PER];
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < KG; ++k) {
            if (s + k * subs >= groups) break;  // the same for every lane of the sub-group
            load(r, (s + k * subs) * GROUP + l * PER, v[k]);
            rotate(sg, v[k]);
            m = sycl::fmax(m, top(v[k]));
        }
        const float scale = step(sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>()));
        if (it.get_local_id(0) == 0) rs[r] = scale;
#pragma unroll
        for (int k = 0; k < KG; ++k) {
            if (s + k * subs >= groups) break;
            put(out + r * K + (s + k * subs) * GROUP + l * PER, v[k], scale);
        }
    });
}

// y = v * inv * w * (1 + s) at the values from c on
inline void modulate(float* v, float inv, const float* w, const float* s, int64_t c) {
    float a[PER];
    load16(w + c, a);
#pragma unroll
    for (int i = 0; i < PER; ++i) v[i] *= inv * a[i];
    if (s) {
        load16(s + c, a);
#pragma unroll
        for (int i = 0; i < PER; ++i) v[i] *= 1.0f + a[i];
    }
}

inline float squares(const float* v) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += v[i] * v[i];
    return s;
}

// ---- the products: a oneDNN matmul a shape, one scratchpad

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

int ns_image_rmbg3_silo_supported(ns_gpu* g, int64_t C) {
    if (C <= 0 || C % GROUP != 0 || C > NSG * GROUP) return 0;
    for (size_t s : g->dev.get_info<sycl::info::device::sub_group_sizes>())
        if (s == SG) return 1;
    return 0;
}

int ns_image_rmbg3_silo_norm(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* w, float eps, const float* s_in, const float* s_out, int64_t r0,
                             int64_t r1, int8_t* q, float* rs) {
    NS_TRY
    if (M <= 0) return 0;
    if (C % GROUP != 0 || C > NSG * GROUP) return ns_fail("ns_image_rmbg3_silo_norm: rows whole groups of 256, at most 4096 wide");
    const int64_t groups = C / GROUP;
    g->q.parallel_for(rows(M, groups), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_id()[0], s = (int) sg.get_group_id()[0];
        const int64_t r = it.get_group(0), c = (int64_t) s * GROUP + l * PER;
        float v[PER];
        load16(x + r * C + c, v);
        const float inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), squares(v), sycl::plus<float>()) / (float) C + eps);
        modulate(v, inv, w, r >= r0 && r < r1 ? s_in : s_out, c);
        rotate(sg, v);
        const float scale = step(sycl::reduce_over_group(it.get_group(), top(v), sycl::maximum<float>()));
        if (it.get_local_id(0) == 0) rs[r] = scale;
        put(q + r * C + c, v, scale);
    });
    return 0;
    NS_CATCH
}

int ns_image_rmbg3_silo_residual(ns_gpu* g, const void* o, float* x, int64_t M, int64_t C, const float* wa, float eps_a, const float* g_in, const float* g_out,
                                 int64_t r0, int64_t r1, const float* wb, float eps_b, const float* s_in, const float* s_out, int8_t* q, float* rs) {
    NS_TRY
    if (M <= 0) return 0;
    if (C % GROUP != 0 || C > NSG * GROUP) return ns_fail("ns_image_rmbg3_silo_residual: rows whole groups of 256, at most 4096 wide");
    const int64_t groups = C / GROUP;
    const half* os = (const half*) o;
    g->q.parallel_for(rows(M, groups), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_id()[0], s = (int) sg.get_group_id()[0];
        const int64_t r = it.get_group(0), c = (int64_t) s * GROUP + l * PER;
        const bool in = r >= r0 && r < r1;
        float v[PER], p[PER], b[PER];
        load16(os + r * C + c, p);
        load16(x + r * C + c, v);
        // rmsnorm of o times its row's scale t: o / sqrt(mean(o^2) + eps / t^2)
        const float t = rs[r];
        float inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), squares(p), sycl::plus<float>()) / (float) C + eps_a / (t * t));
        load16(wa + c, b);
#pragma unroll
        for (int i = 0; i < PER; ++i) p[i] *= inv * b[i];
        load16((in ? g_in : g_out) + c, b);
#pragma unroll
        for (int i = 0; i < PER; ++i) v[i] += p[i] * b[i];
        store16(x + r * C + c, v);
        if (!q) return;  // the same for the whole launch
        inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), squares(v), sycl::plus<float>()) / (float) C + eps_b);
        modulate(v, inv, wb, in ? s_in : s_out, c);
        rotate(sg, v);
        const float scale = step(sycl::reduce_over_group(it.get_group(), top(v), sycl::maximum<float>()));
        if (it.get_local_id(0) == 0) rs[r] = scale;
        put(q + r * C + c, v, scale);
    });
    return 0;
    NS_CATCH
}

int ns_image_rmbg3_silo_swiglu(ns_gpu* g, const void* x, int64_t M, int64_t C, int8_t* q, float* rs) {
    NS_TRY
    if (M <= 0) return 0;
    if (C % GROUP != 0 || C > 4 * NSG * GROUP) return ns_fail("ns_image_rmbg3_silo_swiglu: rows whole groups of 256, at most 16384 wide");
    const half* xs = (const half*) x;
    auto load = [=](int64_t r, int64_t c, float* v) {
        float b[PER];
        load16(xs + r * 2 * C + c, v);
        load16(xs + r * 2 * C + C + c, b);
        // (native: within a few units in the last place, before a rounding to 8 bits)
#pragma unroll
        for (int i = 0; i < PER; ++i) v[i] = v[i] * sycl::native::recip(1.0f + sycl::native::exp(-v[i])) * b[i];
    };
    if (C <= 1 * NSG * GROUP) quantize<1>(g->q, M, C, q, rs, load);
    else if (C <= 2 * NSG * GROUP) quantize<2>(g->q, M, C, q, rs, load);
    else if (C <= 3 * NSG * GROUP) quantize<3>(g->q, M, C, q, rs, load);
    else quantize<4>(g->q, M, C, q, rs, load);
    return 0;
    NS_CATCH
}

int ns_image_rmbg3_silo_rows(ns_gpu* g, const void* x, int64_t M, int64_t K, int8_t* q, float* rs) {
    NS_TRY
    if (M <= 0) return 0;
    if (K % GROUP != 0 || K > NSG * GROUP) return ns_fail("ns_image_rmbg3_silo_rows: rows whole groups of 256, at most 4096 wide");
    const half* xs = (const half*) x;
    quantize<1>(g->q, M, K, q, rs, [=](int64_t r, int64_t c, float* v) { load16(xs + r * K + c, v); });
    return 0;
    NS_CATCH
}

int ns_image_rmbg3_silo_product(ns_gpu* g, const int8_t* q, const float* rs, int64_t M, int64_t K, const int8_t* w, int64_t N, const float* scale, void* out) {
    NS_TRY
    if (M <= 0) return 0;
    Dnn& d = dnn(g);
    const auto S8 = memory::data_type::s8, F32 = memory::data_type::f32;
    const memory::desc smd({M, K}, S8, tag::ab), wmd({K, N}, S8, tag::ba), dmd({M, N}, memory::data_type::f16, tag::ab);
    const memory::desc row({M, 1}, F32, tag::ab), col({1, N}, F32, tag::ab);
    const std::vector<int64_t> key{M, K, N, rs ? 1 : 0};
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        dnnl::post_ops po;
        po.append_binary(dnnl::algorithm::binary_mul, col);
        if (rs) po.append_binary(dnnl::algorithm::binary_mul, row);
        dnnl::primitive_attr attr;
        attr.set_post_ops(po);
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        auto pd = dnnl::matmul::primitive_desc(d.eng, smd, wmd, dmd, attr);
        if (d.prims.size() >= MAX_PRIMS) {
            d.st.wait();
            d.prims.clear();
        }
        it = d.prims.emplace(key, Prim{dnnl::matmul(pd), pd.scratchpad_desc()}).first;
    }
    Prim& p = it->second;
    const size_t need = p.scratch.get_size();
    if (need > d.scratch_cap) {
        d.st.wait();
        if (d.scratch) sycl::free(d.scratch, g->q);
        d.scratch = sycl::malloc_device(need, g->q);
        d.scratch_cap = d.scratch ? need : 0;
        if (!d.scratch) return ns_fail("ns_image_rmbg3_silo_product: no scratchpad of " + std::to_string(need >> 20) + " MiB");
    }
    std::unordered_map<int, memory> args{{DNNL_ARG_SRC, mem(smd, d.eng, q)}, {DNNL_ARG_WEIGHTS, mem(wmd, d.eng, w)}, {DNNL_ARG_DST, mem(dmd, d.eng, out)},
                                         {DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, mem(col, d.eng, scale)}};
    if (rs) args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(1) | DNNL_ARG_SRC_1, mem(row, d.eng, rs)});
    if (need) args.insert({DNNL_ARG_SCRATCHPAD, mem(p.scratch, d.eng, d.scratch)});
    p.p.execute(d.st, args);
    return 0;
    } catch (const dnnl::error& e) { return ns_fail(std::string("oneDNN (int8 product): ") + e.what());
    NS_CATCH
}

}  // extern "C"
