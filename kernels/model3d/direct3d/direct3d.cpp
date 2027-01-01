#include "ns.h"
// Direct3D-V3 9e5dbb76, sparse_atten.py, sparse_dit.py and decoder.py.
// Copyright (c) 2026 Direct3D-V3 contributors. MIT, see docs/direct3d/LICENSE.
#include "ns_internal.hpp"
#include "direct3d.h"
#include <sycl/sycl.hpp>
namespace {
using bf = sycl::ext::oneapi::bfloat16;
inline float get(const void* p, int dt, size_t i) {
    if (dt == 0) return static_cast<const float*>(p)[i];
    if (dt == 1) return float(static_cast<const sycl::half*>(p)[i]);
    return float(static_cast<const bf*>(p)[i]);
}
inline void put(void* p, int dt, size_t i, float x) {
    if (dt == 0) static_cast<float*>(p)[i] = x;
    else if (dt == 1) static_cast<sycl::half*>(p)[i] = x;
    else static_cast<bf*>(p)[i] = x;
}
}
extern "C" int ns_model3d_direct3d_cast(ns_gpu* g, const void* x, int from, void* y, int to, int64_t n) {
    NS_TRY
    if (!x || !y || n <= 0 || from < 0 || from > 2 || to < 0 || to > 2) return ns_fail("direct3d cast");
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { put(y,to,i[0],get(x,from,i[0])); });
    return 0;
    NS_CATCH
}
// Interleaved per-voxel or broadcast per-timestep [shift, scale, gate] pairs.
// When mod is absent, write SiLU(x) to dst. Otherwise operate on dst in place.
extern "C" int ns_model3d_direct3d_mod(ns_gpu* g, void* dst, const void* x, const void* mod, int dt,
                                      int64_t rows, int width, int slot, int per_row) {
    NS_TRY
    if (!dst || (!mod && !x) || rows <= 0 || width <= 0 || slot < 0 || slot > 5 || (dt != 1 && dt != 2))
        return ns_fail("direct3d modulation");
    g->q.parallel_for(sycl::range<2>(rows,width), [=](sycl::id<2> rc) {
        const size_t i = rc[0]*width + rc[1];
        const size_t j = ((per_row ? rc[0]*6 : 0)+slot)*width + rc[1];
        if (!mod) {
            float a = get(x,dt,i);
            put(dst,dt,i,a/(1.f + sycl::exp(-a)));
        } else {
            float a = get(dst,dt,i), b = get(mod,dt,j);
            put(dst,dt,i, x ? a + get(x,dt,i)*b : a*(1.f+get(mod,dt,j+width))+b);
        }
    });
    return 0;
    NS_CATCH
}
// One work group per head. Adjacent complex pairs, 16 frequencies per axis.
// Cross-attention has RMS normalization only.
extern "C" int ns_model3d_direct3d_qk(ns_gpu* g, void* x, int dt, int64_t rows, const float* phases, const float* gain) {
    NS_TRY
    if (!x || !gain || rows <= 0 || (dt != 1 && dt != 2)) return ns_fail("direct3d qk");
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(rows*16*64),sycl::range<1>(64)), [=](sycl::nd_item<1> it) {
        const size_t h = it.get_group(0), lane = it.get_local_id(0), i = h*96 + lane*2;
        float a = 0, b = 0;
        if (lane < 48) {
            a = get(x,dt,i); b = get(x,dt,i+1);
            if (phases) {
                const float* cs = phases + (h/16)*96 + lane*2;
                float t = a*cs[0]-b*cs[1];
                b = b*cs[0]+a*cs[1]; a = t;
            }
        }
        float ss = sycl::reduce_over_group(it.get_group(),a*a+b*b,sycl::plus<float>());
        if (lane < 48) {
            float inv = sycl::rsqrt(ss/96.f+1.e-6f);
            put(x,dt,i,a*inv*gain[2*lane]);
            put(x,dt,i+1,b*inv*gain[2*lane+1]);
        }
    });
    return 0;
    NS_CATCH
}
// Gather 8 heads in window order (part 2 means all 16, in place order).
// Pad 96 to the shared 128-wide flash kernel. Scale Q to retain 1/sqrt(96).
extern "C" int ns_model3d_direct3d_heads(ns_gpu* g, const void* x, void* y, int dt, int64_t n,
                                        const int32_t* order, int part, int mode) {
    NS_TRY
    if (!x || !y || n <= 0 || part < 0 || part > 2 || (part!=2 && !order) || (dt != 1 && dt != 2))
        return ns_fail("direct3d windows");
    const size_t width=part==2 ? 2048 : 1024;
    g->q.parallel_for(sycl::range<2>(n,width), [=](sycl::id<2> rc) {
        const size_t row=part==2 ? rc[0] : size_t(order[rc[0]]);
        if (row>=size_t(n)) return;
        const size_t col=rc[1]%128, i=rc[0]*width+rc[1];
        const size_t j=row*1536+(part==1?768:0)+(rc[1]/128)*96+col;
        if (mode==1) {
            if (col<96) put(y,dt,j,get(x,1,i));
        } else {
            float a=col<96 ? get(x,dt,j) : 0.f;
            put(y,1,i,mode==2 ? a*1.15470053838f : a);
        }
    });
    return 0;
    NS_CATCH
}
