// FishOmni inference, following fish-speech 0f8a12e8, fish_omni/{layers,moe,tower}.py.
// The residual stream and all partial products stay float32.
#include "ns.h"
#include "ns_internal.hpp"
#include "drama3.h"
#include <limits>
#include <sycl/sycl.hpp>

namespace {
using namespace sycl;
using P = const void*;
using F = const float*;
using H = const half*;
using U = const uint8_t*;
inline float sig(float x) { return 1.f / (1.f + sycl::exp(-x)); }
inline float silu(float x) { return x * sig(x); }
inline nd_range<1> groups(int n, int width) {
    return nd_range<1>(range<1>(size_t(n)*width),range<1>(width));
}

// GGML Q4_K: two half super-scales, twelve bytes of 6-bit scales and
// minima, then four groups of 32 bytes holding low and high nibbles.
inline float q4(U b, int i) {
    int j = i / 32;
    U s = b + 4;
    int d = j < 4 ? s[j]&63 : (s[j+4]&15) | ((s[j-4]>>6)<<4);
    int m = j < 4 ? s[j+4]&63 : (s[j+4]>>4) | ((s[j]>>6)<<4);
    int v = (b[16 + (j/2)*32 + i%32] >> ((j%2)*4)) & 15;
    return float(H(b)[0]) * (d*v) - float(H(b)[1]) * m;
}

template<int Bits=8>
void mv(queue& q, P w, F x, float* y, int n, int k, bool add=false, F ids=nullptr) {
    // One work group per output. Routed products select eight expert
    // matrices on device; only the down projection has distinct inputs.
    q.parallel_for(groups(n*(ids ? 8 : 1),64), [=](nd_item<1> it) {
        int row = it.get_group(0), lane = it.get_local_id(0);
        int expert = row/n;
        int r = ids ? int(ids[expert])*n + row%n : row;
        F src = x + (ids && k==512 ? expert*k : 0);
        float sum = 0;
        for (int i=lane; i<k; i+=64) {
            int at = r*k+i;
            float v;
            if constexpr (Bits==16) v = float(H(w)[at]);
            else if constexpr (Bits==8) {
                U b = U(w) + (at/32)*34;
                v = float(H(b)[0]) * int8_t(b[2+i%32]);
            } else v = q4(U(w)+(at/256)*144, i%256);
            sum += v * src[i];
        }
        sum = reduce_over_group(it.get_group(),sum,plus<float>());
        if (!lane) y[row] = (add ? y[row] : 0.f) + sum;
    });
}

void norm(queue& q, F x, P w, float* y) {
    q.parallel_for(groups(1,256), [=](nd_item<1> it) {
        int l = it.get_local_id(0);
        float ss = 0;
        for (int i=l;i<2048;i+=256) ss += x[i]*x[i];
        float r = rsqrt(reduce_over_group(it.get_group(),ss,plus<float>())/2048.f+1e-6f);
        for (int i=l;i<2048;i+=256) y[i] = x[i]*r*(1.f+F(w)[i]);
    });
}

void swiglu(queue& q, float* x, F up, int n) {
    q.parallel_for(range<1>(n), [=](id<1> i){ x[i] = silu(x[i])*up[i]; });
}

// The tower has one contiguous Q and one contiguous gate. The backbone
// interleaves Q and gate per head, and uses split-half partial RoPE.
void attend(queue& q, float* a, F qn, F kn, float* kv, int pos, bool tower) {
    float* query = a + 9216;
    float* scores = a + 13312; // 16 x up to 2048
    q.parallel_for(groups(18,256), [=](nd_item<1> it) {
        int h=it.get_group(0), i=it.get_local_id(0);
        bool key=h>=16;
        int off = key ? 8192+(h-16)*256 : h*(tower?256:512);
        float v=a[off+i];
        float r=rsqrt(reduce_over_group(it.get_group(),v*v,plus<float>())/256.f+1e-6f);
        F w=key ? kn : qn;
        v *= r*(1.f+w[i]);
        if (i<64) {
            int pair=tower ? i^1 : i^32;
            float other=a[off+pair]*r*(1.f+w[pair]);
            int freq=tower ? i/2 : i%32;
            float angle=pos*sycl::pow(1.e7f,-float(freq)/32.f);
            v=v*sycl::cos(angle)+(pair<i ? other : -other)*sycl::sin(angle);
        }
        if (key) {
            int j=pos*1024+(h-16)*256+i;
            kv[j]=v;
            kv[j+512]=a[off+i+512];
        } else query[h*256+i]=v;
    });
    int t=pos+1;
    q.parallel_for(groups(16*t,64), [=](nd_item<1> it) {
        int b=it.get_group(0), h=b/t, l=it.get_local_id(0);
        float v=0;
        for (int i=l;i<256;i+=64) v+=query[h*256+i]*kv[(b%t)*1024+(h/8)*256+i];
        v=reduce_over_group(it.get_group(),v,plus<float>());
        if (!l) scores[b]=v/16.f;
    });
    q.parallel_for(groups(16,256), [=](nd_item<1> it) {
        int h=it.get_group(0), l=it.get_local_id(0);
        float* s=scores+h*t;
        float m=-std::numeric_limits<float>::infinity();
        for (int i=l;i<t;i+=256) m=sycl::fmax(m,s[i]);
        m=reduce_over_group(it.get_group(),m,maximum<float>());
        float z=0;
        for (int i=l;i<t;i+=256) { s[i]=sycl::exp(s[i]-m); z+=s[i]; }
        z=reduce_over_group(it.get_group(),z,plus<float>());
        group_barrier(it.get_group());
        float v=0;
        for (int i=0;i<t;i++) v+=s[i]*kv[i*1024+512+(h/8)*256+l];
        query[h*256+l]=v/z*sig(a[(tower ? 4096+h*256 : h*512+256)+l]);
    });
}

void delta(queue& q, P const* w, float* x, float* a, float* state) {
    float *z=a+8192, *alpha=z+4096, *beta=alpha+32, *out=beta+32;
    mv(q,w[0],x,a,8192,2048);
    mv(q,w[1],x,z,4096,2048);
    mv(q,w[2],x,alpha,32,2048);
    mv(q,w[3],x,beta,32,2048);
    H conv=H(w[4]);
    F log_a=F(w[5]), bias=F(w[6]), scale=F(w[7]);
    q.parallel_for(range<1>(8192),[=](id<1> idx) {
        int i=idx[0];
        float v=a[i]*float(conv[4*i+3]);
        for (int j=0;j<3;j++) {
            v+=state[j*8192+i]*float(conv[4*i+j]);
            state[j*8192+i]=j==2 ? a[i] : state[(j+1)*8192+i];
        }
        a[i]=silu(v);
    });
    q.parallel_for(groups(32,128),[=](nd_item<1> it){
        int h=it.get_group(0), l=it.get_local_id(0), i=h*128+l;
        float v=a[i];
        a[i]=v*rsqrt(reduce_over_group(it.get_group(),v*v,plus<float>())+1e-6f);
        if (!l) {
            float u=alpha[h]+bias[h];
            alpha[h]=sycl::exp(-sycl::exp(log_a[h])*(sycl::fmax(u,0.f)+sycl::log1p(sycl::exp(-sycl::fabs(u)))));
            beta[h]=sig(beta[h]);
        }
    });
    // Each group updates a value column. State is [head,value,key].
    q.parallel_for(groups(4096,128),[=](nd_item<1> it){
        int col=it.get_group(0), h=col/128, l=it.get_local_id(0);
        int i=col*128+l+3*8192, j=(h/2)*128+l;
        float s=state[i]*alpha[h], key=a[2048+j];
        float old=reduce_over_group(it.get_group(),s*key,plus<float>());
        s+=key*beta[h]*(a[4096+col]-old);
        state[i]=s;
        float v=reduce_over_group(it.get_group(),s*a[j],plus<float>());
        if (!l) out[col]=v*0.08838834764831845f;
    });
    q.parallel_for(groups(32,128),[=](nd_item<1> it) {
        int i=it.get_global_id(0);
        float v=out[i];
        out[i]=v*rsqrt(reduce_over_group(it.get_group(),v*v,plus<float>())/128.f+1e-6f)*scale[i%128]*silu(z[i]);
    });
}

void moe(queue& q, P const* w, F x, float* a, float* residual) {
    float *ids=a+256,*prob=ids+8,*gate=prob+8,*up=gate+4096,*down=up+4096;
    float *shared=down+16384,*sg=shared+2048;
    mv<16>(q,w[0],x,a,256,2048);
    mv<16>(q,w[1],x,sg,1,2048);
    q.parallel_for(groups(1,256),[=](nd_item<1> it) {
        int i=it.get_local_id(0);
        float v=a[i], mx=0, z=0;
        for (int j=0;j<8;j++) {
            float top=reduce_over_group(it.get_group(),v,maximum<float>());
            int k=reduce_over_group(it.get_group(),v==top ? i : 256,minimum<int>());
            if (i==k) v=-std::numeric_limits<float>::infinity();
            if (j==0) mx=top;
            float p=sycl::exp(top-mx);
            z+=p;
            if (!i) { ids[j]=sycl::min(k,255); prob[j]=p; }
        }
        if (!i) for (int j=0;j<8;j++) prob[j]/=z;
    });
    mv<4>(q,w[2],x,gate,512,2048,false,ids);
    mv<4>(q,w[3],x,up,512,2048,false,ids);
    swiglu(q,gate,up,4096);
    mv<4>(q,w[4],gate,down,2048,512,false,ids);
    mv<16>(q,w[5],x,gate,512,2048);
    mv<16>(q,w[6],x,up,512,2048);
    swiglu(q,gate,up,512);
    mv<16>(q,w[7],gate,shared,2048,512);
    q.parallel_for(range<1>(2048),[=](id<1> idx) {
        int i=idx[0];
        float v=shared[i]*sig(*sg);
        for (int j=0;j<8;j++) v+=prob[j]*down[j*2048+i];
        residual[i]+=v;
    });
}
} // namespace

extern "C" int ns_audio_drama3_backbone(ns_gpu* g, P const* w, float* x, float* s,
                                         float* state, int pos, int full) {
    NS_TRY
    if (pos<0 || pos>=2048) return ns_fail("Drama 3: position out of bounds");
    auto& q=g->q;
    float* a=s+2048;
    norm(q,x,w[0],s);
    if (full) {
        mv(q,w[1],s,a,8192,2048);
        mv(q,w[2],s,a+8192,512,2048);
        mv(q,w[3],s,a+8704,512,2048);
        attend(q,a,F(w[4]),F(w[5]),state,pos,false);
        mv(q,w[6],a+9216,x,2048,4096,true);
        w+=7;
    } else {
        delta(q,w+1,s,a,state);
        mv(q,w[9],a+12352,x,2048,4096,true);
        w+=10;
    }
    norm(q,x,w[0],s);
    moe(q,w+1,s,a,x);
    return 0;
    NS_CATCH
}

extern "C" int ns_audio_drama3_tower(ns_gpu* g, P const* w, float* x, float* s,
                                      float* state, int pos, int code, F unseen) {
    NS_TRY
    if (pos<0 || pos>=2048 || code < -1 || code>=4096) return ns_fail("Drama 3: invalid tower row");
    auto& q=g->q;
    H emb=H(w[0]);
    q.parallel_for(range<1>(2048),[=](id<1> idx) {
        int i=idx[0];
        s[i]=(code<0 ? 0.f : float(emb[code*2048+i]))+(unseen ? unseen[i] : 0.f);
    });
    norm(q,s,w[1],s);
    norm(q,x,w[2],s+2048);
    mv(q,w[3],s,x,2048,4096);
    norm(q,x,w[4],s);
    float *a=s+2048;
    mv(q,w[5],s,a,9216,2048);
    attend(q,a,F(w[6]),F(w[7]),state,pos,true);
    mv(q,w[8],a+9216,x,2048,4096,true);
    norm(q,x,w[9],s);
    mv(q,w[10],s,a,6144,2048);
    mv(q,w[11],s,a+6144,6144,2048);
    swiglu(q,a,a+6144,6144);
    mv(q,w[12],a,x,2048,6144,true);
    norm(q,x,w[13],x);
    return 0;
    NS_CATCH
}

extern "C" int ns_audio_drama3_head(ns_gpu* g, F scale, P w, float* x, float* out, int rows) {
    NS_TRY
    if (scale) norm(g->q,x,scale,x);
    if (w) mv<16>(g->q,w,x,out,rows,2048);
    return 0;
    NS_CATCH
}
