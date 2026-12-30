// Gemma 4 dense 31B. Layout reference: llama.cpp de7fa0a3, src/models/gemma4.cpp.
// The attention reduction follows NextSYCL kernels/llm/llama/llama.cpp at 2b55de1a.
#include "ns_internal.hpp"
#include "gemma4.h"
#include <cmath>

extern "C" int ns_llm_gemma4_point(ns_gpu* g, float* x, const float* other, int n, int mode) {
    NS_TRY
    if (n <= 0 || mode < 0 || mode > 3 || ((mode == 1 || mode == 2) && !other)) return ns_fail("gemma4 point shape");
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        float a = x[id];
        if (mode == 0) x[id] = a * sycl::sqrt(5376.f);
        if (mode == 1) x[id] = 0.5f * a * (1.f + sycl::tanh(0.7978845608f * a * (1.f + 0.044715f * a * a))) * other[id];
        if (mode == 2) x[id] = a * other[0];
        if (mode == 3) x[id] = 30.f * sycl::tanh(a / 30.f);
    });
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_gemma4_attention(ns_gpu* g, float* q, const float* k, const float* v,
    const float* qn, const float* kn, const float* factors, void* kc, void* vc,
    float* out, int t, int pos, int global) {
    NS_TRY
    if (t < 1 || t > 8192 || pos < 0 || pos > 8192-t || (!global && !v)) return ns_fail("gemma4 context");
    const int d = global ? 512 : 256, hk = global ? 4 : 16, kv = d*hk;
    const int stride = 32*d, heads = 32 + 2*hk, half = d/2;
    const float logbase = std::log(global ? 1000000.f : 10000.f);
    auto K = static_cast<sycl::half*>(kc);
    auto V = static_cast<sycl::half*>(vc);
    g->q.parallel_for(sycl::nd_range<1>(size_t(t*heads)*half, half), [=](sycl::nd_item<1> it) {
        const int h = it.get_group(0)%heads, row = it.get_group(0)/heads, i = it.get_local_id(0);
        const int j = (row*hk+(h-32)%hk)*d + i;
        const int u = (row*32+h)*d+i;
        const bool value = h >= 32+hk;
        const float* src = h < 32 ? q+u : (value && v ? v : k)+j;
        float a = src[0], b = src[half];
        float sum = sycl::reduce_over_group(it.get_group(), a*a+b*b, sycl::plus<float>());
        float norm = sycl::rsqrt(sum/d + 1.e-6f);
        if (value) {
            V[pos*kv+j] = a*norm;
            V[pos*kv+j+half] = b*norm;
        } else {
            const float* w = h < 32 ? qn : kn;
            a *= norm*w[i];
            b *= norm*w[i+half];
            float angle = (pos+row)*sycl::exp(-float(i)*logbase/half);
            if (global) angle /= factors[i];
            const float c = sycl::cos(angle), s = sycl::sin(angle);
            if (h < 32) {
                q[u] = a*c-b*s; q[u+half] = a*s+b*c;
            } else {
                K[pos*kv+j] = a*c-b*s; K[pos*kv+j+half] = a*s+b*c;
            }
        }
    });
    // Unit attention scale. Window includes the current token. Each subgroup
    // computes a score, then the group reduces the softmax for one query.
    constexpr int wg = 128;
    const int cap = global ? pos+t : std::min(pos+t,1024);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float,1> scores(sycl::range<1>(cap),h);
        h.parallel_for(sycl::nd_range<1>(size_t(t*32)*wg,wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            const int tid = it.get_local_id(0), lane = sg.get_local_id()[0];
            const int r = it.get_group(0)/32, head = it.get_group(0)%32, offset = (head/(32/hk))*d;
            const int end = pos+r+1, n = sycl::min(end,cap), start = end-n;
            const int qi = r*stride+head*d;
            float mx = -INFINITY;
            for (int j=sg.get_group_id()[0]; j<n; j+=wg/32) {
                float a = 0.f;
                for (int i=lane; i<d; i+=32) a += q[qi+i]*float(K[(j+start)*kv+offset+i]);
                a = sycl::reduce_over_group(sg,a,sycl::plus<float>());
                if (!lane) scores[j]=a;
                mx=sycl::fmax(mx,a);
            }
            mx=sycl::reduce_over_group(grp,mx,sycl::maximum<float>());
            sycl::group_barrier(grp);
            float sum = 0.f;
            for (int j=tid; j<n; j+=wg) {
                float a=sycl::exp(scores[j]-mx);
                scores[j]=a; sum+=a;
            }
            sum=sycl::reduce_over_group(grp,sum,sycl::plus<float>());
            sycl::group_barrier(grp);
            for (int i=tid;i<d;i+=wg) {
                float a=0.f;
                for (int j=0;j<n;++j) a+=scores[j]*float(V[(j+start)*kv+offset+i]);
                out[qi+i]=a/sum;
            }
        });
    });
    return 0;
    NS_CATCH
}
