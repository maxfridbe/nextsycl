// xmx.hpp: the matrix unit from sub-group code (16 lanes) for the museglimmernvfp4 silo's kernels that need 256 registers a thread: the
// OpenCL extension cl_intel_subgroup_matrix_multiply_accumulate, which the GPU compiler provides as built-ins (declared here). Why not
// ESIMD, as mgn.hpp's: the vector backend compiles ahead for 128 registers whatever the grf_size property says (oneAPI 2026.1: the
// built library's kernels say grf_count 128, their wide vectors spill to memory); for sub-group kernels the property holds.
//
// The operands are ESIMD's, a lane a column of 16:
//   a: 8 rows of 32 bytes; lane l holds row m's bytes 2 l, 2 l + 1 as element m - one block read of [8][32] bytes;
//   b: 8 dwords a lane (dword i of lane n: column n's inputs i of the depth) - one block read of [8][16] dwords;
//   the result: lane n, element m = acc[m] + sum over the depth of a[m] b[n].
#pragma once
#include "mgn.hpp"

namespace mgnx {
typedef short s8v __attribute__((ext_vector_type(8)));
typedef unsigned short u8v __attribute__((ext_vector_type(8)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef unsigned int d8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
}  // namespace mgnx

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL mgnx::i8v intel_sub_group_i8_i8_matrix_mad_k32(mgnx::s8v a, mgnx::i8v b, mgnx::i8v acc);
SYCL_EXTERNAL mgnx::f8v intel_sub_group_f16_f16_matrix_mad_k16(mgnx::s8v a, mgnx::i8v b, mgnx::f8v acc);
SYCL_EXTERNAL mgnx::u8v intel_sub_group_block_read_us8(const __attribute__((opencl_global)) unsigned short* p);
SYCL_EXTERNAL mgnx::d8v intel_sub_group_block_read8(const __attribute__((opencl_global)) unsigned int* p);
// a lane's 32 bytes towards the caches (the compiler's own built-in: sycl::ext::oneapi::experimental::prefetch with prefetch_hint_L1 became
// a prefetch to the shared cache only, L1 uncached); 4: both caches
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_prefetch_global_uint8(const __attribute__((opencl_global)) mgnx::d8v* p, int at, int caches);
#endif

namespace mgnx {
constexpr int SG = 16;
template <typename T>
inline auto gptr(const T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p).get_decorated();
}
// 256 bytes: the A operand of 8 rows
inline s8v load_a(const void* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return (s8v) intel_sub_group_block_read_us8(gptr(static_cast<const unsigned short*>(p)));
#else
    (void) p;
    return {};
#endif
}
// 512 bytes: the B operand of 16 columns
inline i8v load_b(const void* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return (i8v) intel_sub_group_block_read8(gptr(static_cast<const unsigned int*>(p)));
#else
    (void) p;
    return {};
#endif
}
// 1 KB at p towards the core's own cache. Threads that read the same tiles at the same moment all miss together and
// each fetches them again: one of them asks for the tiles ahead of all
inline void ahead(const void* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto* q = gptr(reinterpret_cast<const d8v*>(static_cast<const uint8_t*>(p) + 32 * lane));
    __builtin_IB_lsc_prefetch_global_uint8(q, 0, 4);
    __builtin_IB_lsc_prefetch_global_uint8(q, 16, 4);
#else
    (void) p; (void) lane;
#endif
}
inline i8v mad8(s8v a, i8v b, i8v c) {
#ifdef __SYCL_DEVICE_ONLY__
    return intel_sub_group_i8_i8_matrix_mad_k32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}
inline f8v mad16(s8v a, i8v b, f8v c) {
#ifdef __SYCL_DEVICE_ONLY__
    return intel_sub_group_f16_f16_matrix_mad_k16(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

template <typename F>
struct Wide {
    F f;
    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};
// `global` threads of 256 registers in work-groups of `local`
template <typename F>
inline void launch(sycl::queue& q, size_t global, size_t local, F f) {
    q.parallel_for(sycl::nd_range<1>(global * SG, local * SG), Wide<F>{f});
}
}  // namespace mgnx
