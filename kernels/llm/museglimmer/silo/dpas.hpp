// dpas.hpp: the museglimmer silo's int8 DPAS on operands held in registers - the Xe2 sub-group (16 lanes) matrix
// multiply-add of the OpenCL extension cl_intel_subgroup_matrix_multiply_accumulate, which the GPU compiler provides as a
// built-in (declared here; joint_matrix reaches the same instruction, but only from memory). The shapes (sub-groups of
// 16, K 32, 8-bit integers both sides):
//   a: M rows of 32 int8 (M = 8, 4, 2 or 1): lane l holds row m's bytes 2l, 2l + 1 as a short (element m);
//   b: 32 x 16: lane n holds column n's 32 values as 8 dwords (dword i: K 4i .. 4i + 3, the low byte first);
//   the result: lane n, element m = acc[m] + sum_k a[m][k] b[k][n] (exact int32).
// So a K-quant weight row a lane (the B operand) is decoded in that lane's registers and fed to the instruction
// without a trip through local memory.
#ifndef NS_MG_DPAS_HPP
#define NS_MG_DPAS_HPP
#include <sycl/sycl.hpp>

namespace mgdp {
typedef short s8v __attribute__((ext_vector_type(8)));
typedef short s4v __attribute__((ext_vector_type(4)));
typedef short s2v __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef int i4v __attribute__((ext_vector_type(4)));
typedef int i2v __attribute__((ext_vector_type(2)));
}  // namespace mgdp

namespace mgdp {
typedef unsigned short u8v __attribute__((ext_vector_type(8)));
typedef unsigned short u4v __attribute__((ext_vector_type(4)));
typedef unsigned short u2v __attribute__((ext_vector_type(2)));
}  // namespace mgdp

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL mgdp::i8v intel_sub_group_i8_i8_matrix_mad_k32(mgdp::s8v a, mgdp::i8v b, mgdp::i8v acc);
SYCL_EXTERNAL mgdp::i4v intel_sub_group_i8_i8_matrix_mad_k32(mgdp::s4v a, mgdp::i8v b, mgdp::i4v acc);
SYCL_EXTERNAL mgdp::i2v intel_sub_group_i8_i8_matrix_mad_k32(mgdp::s2v a, mgdp::i8v b, mgdp::i2v acc);
SYCL_EXTERNAL int intel_sub_group_i8_i8_matrix_mad_k32(short a, mgdp::i8v b, int acc);
// the sub-group block reads (cl_intel_subgroups_short): element m of lane l = p[16 m + l]
SYCL_EXTERNAL mgdp::u8v intel_sub_group_block_read_us8(const __attribute__((opencl_global)) unsigned short* p);
SYCL_EXTERNAL mgdp::u4v intel_sub_group_block_read_us4(const __attribute__((opencl_global)) unsigned short* p);
SYCL_EXTERNAL mgdp::u2v intel_sub_group_block_read_us2(const __attribute__((opencl_global)) unsigned short* p);
SYCL_EXTERNAL unsigned short intel_sub_group_block_read_us(const __attribute__((opencl_global)) unsigned short* p);
#endif

namespace mgdp {
// M rows' A operand (the type the built-in takes) and result
template <int M> struct Op;
template <> struct Op<8> { using a = s8v; using c = i8v; };
template <> struct Op<4> { using a = s4v; using c = i4v; };
template <> struct Op<2> { using a = s2v; using c = i2v; };
template <> struct Op<1> { using a = short; using c = int; };

// row m's element of a result (the scalar type has one row)
template <typename V> inline int el(const V& v, int m) { return v[m]; }
inline int el(int v, int) { return v; }

// a . b, the int32 sums of M rows x 16 columns (lane n: column n)
template <int M> inline typename Op<M>::c mad(typename Op<M>::a a, i8v b) {
#ifdef __SYCL_DEVICE_ONLY__
    typename Op<M>::c z = {};
    return intel_sub_group_i8_i8_matrix_mad_k32(a, b, z);
#else
    (void) a; (void) b;
    return {};
#endif
}

// M consecutive rows of 32 bytes (global memory, 16-byte aligned) as the A operand: one block read, lane l row m's
// short l
template <int M> inline typename Op<M>::a load_a(const int8_t* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    (void) lane;
    auto gp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(reinterpret_cast<const unsigned short*>(p))
                  .get_decorated();
    if constexpr (M == 8) return (s8v) intel_sub_group_block_read_us8(gp);
    else if constexpr (M == 4) return (s4v) intel_sub_group_block_read_us4(gp);
    else if constexpr (M == 2) return (s2v) intel_sub_group_block_read_us2(gp);
    else return (short) intel_sub_group_block_read_us(gp);
#else
    // (the host's copy of a kernel never runs)
    (void) p; (void) lane;
    return typename Op<M>::a{};
#endif
}
}  // namespace mgdp
#endif
