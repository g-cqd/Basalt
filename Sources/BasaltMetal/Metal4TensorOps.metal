// Metal 4.0 inline TensorOps / GPU Neural Accelerators (NAX, Apple10+ M5/M6):
// All MSL 4 / Metal Performance Primitives (`<metal_tensor>`, `mpp::tensor_ops::matmul2d`) kernels
// are guarded behind `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400` so Metal 3.x
// toolchains compile cleanly with zero warnings while macOS 26/27 Metal 4 toolchains emit native
// inline `tensor_inline` + `matmul2d` NAX kernels.
#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct Metal4GEMMParams {
    uint rows;     // M
    uint columns;  // N
    uint inner;    // K
};

/// Metal 4 inline NAX FP16 GEMM (`C[M, N] = A[M, K] * B[N, K]^T`) accumulated in FP32 via
/// `mpp::tensor_ops::matmul2d` over zero-allocation `tensor_inline` buffer views.
kernel void gemm_nax_fp16_f32a(
    device half *aPtr [[buffer(0)]],
    device half *bPtr [[buffer(1)]],
    device float *cPtr [[buffer(2)]],
    constant Metal4GEMMParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, mpp::tensor_ops::dynamic_length_v<int>, false, true, false);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int, 2>, tensor_inline> A(
        aPtr, dextents<int, 2>(int(p.inner), int(p.rows)));
    tensor<device half, dextents<int, 2>, tensor_inline> B(
        bPtr, dextents<int, 2>(int(p.inner), int(p.columns)));
    tensor<device float, dextents<int, 2>, tensor_inline> C(
        cPtr, dextents<int, 2>(int(p.columns), int(p.rows)));
    auto aSlice = A.slice(0, int(tg.y * 64u));
    auto bSlice = B.slice(0, int(tg.x * 64u));
    auto cSlice = C.slice(int(tg.x * 64u), int(tg.y * 64u));
    op.run(aSlice, bSlice, cSlice);
}

/// Metal 4 inline NAX BF16 GEMM (`C[M, N] = A[M, K] * B[N, K]^T`) accumulated in FP32 via
/// `mpp::tensor_ops::matmul2d`, preserving full 8-bit BF16 exponent dynamic range.
kernel void gemm_nax_bf16_f32a(
    device bfloat *aPtr [[buffer(0)]],
    device bfloat *bPtr [[buffer(1)]],
    device float *cPtr [[buffer(2)]],
    constant Metal4GEMMParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, mpp::tensor_ops::dynamic_length_v<int>, false, true, false);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> A(
        aPtr, dextents<int, 2>(int(p.inner), int(p.rows)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> B(
        bPtr, dextents<int, 2>(int(p.inner), int(p.columns)));
    tensor<device float, dextents<int, 2>, tensor_inline> C(
        cPtr, dextents<int, 2>(int(p.columns), int(p.rows)));
    auto aSlice = A.slice(0, int(tg.y * 64u));
    auto bSlice = B.slice(0, int(tg.x * 64u));
    auto cSlice = C.slice(int(tg.x * 64u), int(tg.y * 64u));
    op.run(aSlice, bSlice, cSlice);
}
#endif

/// Metal 3.x-compatible anchor kernel ensuring `Metal4TensorOps.metal` always links cleanly
/// into `default.metallib` across every macOS SDK version.
kernel void metal4_tier_probe_nop(
    device uint *flag [[buffer(0)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) { flag[0] = 1u; }
}
