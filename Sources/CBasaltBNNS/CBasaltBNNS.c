#include "include/CBasaltBNNS.h"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#include <Accelerate/Accelerate.h>
#include <stddef.h>
#include <string.h>

// BNNSDataLayoutRowMajorMatrix numbers extents innermost-first (size[0]=columns, size[1]=rows) — same order TensorShape uses, so shapes cross this boundary unreversed.
static BNNSNDArrayDescriptor matrix(BNNSDataType type, int rows, int columns, void *data) {
    BNNSNDArrayDescriptor d;
    memset(&d, 0, sizeof d);
    d.layout = BNNSDataLayoutRowMajorMatrix;
    d.size[0] = (size_t)columns;
    d.size[1] = (size_t)rows;
    d.stride[0] = 1;
    d.stride[1] = (size_t)columns;
    d.data = data;
    d.data_type = type;
    d.data_scale = 1.0f;
    d.data_bias = 0.0f;
    return d;
}

// transA=false, transB=true: BNNS reads B (the weight matrix) in the layout the model file already stores it in, with no copy.
static int matmul(BNNSDataType activationType, BNNSDataType weightType,
                  const void *A, const void *B, float *C, int m, int n, int k) {
    BNNSNDArrayDescriptor a = matrix(activationType, m, k, (void *)(uintptr_t)A);
    BNNSNDArrayDescriptor b = matrix(weightType, n, k, (void *)(uintptr_t)B);
    BNNSNDArrayDescriptor c = matrix(BNNSDataTypeFloat32, m, n, C);
    return BNNSMatMul(false, true, 1.0f, &a, &b, &c, NULL, NULL);
}

// Non-deprecated Apple AMX BLAS path for fp32 GEMM/GEMV (+34% faster M=1 decode vs deprecated BNNSMatMul).
int basalt_bnns_matmul_f32(const float *A, const float *B, float *C, int m, int n, int k) {
    if (!A || !B || !C || m <= 0 || n <= 0 || k <= 0) {
        return -1;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0f, A, k, B, k, 0.0f, C, n);
    return 0;
}

// Accelerate BLAS has no cblas_hgemm, so fp16 and mixed fp32 x fp16 remain on BNNS.
int basalt_bnns_matmul_f16(const _Float16 *A, const _Float16 *B, float *C, int m, int n,
                           int k) {
    return matmul(BNNSDataTypeFloat16, BNNSDataTypeFloat16, A, B, C, m, n, k);
}

int basalt_bnns_matmul_f32_f16(const float *A, const _Float16 *B, float *C,
                              int m, int n, int k) {
    return matmul(BNNSDataTypeFloat32, BNNSDataTypeFloat16, A, B, C, m, n, k);
}

// Verified on M2 Pro / 26B5112a; the value probe, not the OS, enables it.
// A separate optional capability: retain the widened-weight path if mixed
// descriptors are unsupported or if this build narrows activations/results.
bool basalt_bnns_mixed_available(void) {
    const float a[] = {0x1.001p0f, 4095.0f, 1.0e10f, -1.0e-10f};
    const _Float16 b[] = {1, 0, 0, 0, 0, 1, 0, 0,
                         0, 0, 1, 0, 0, 0, 0, 1};
    float c[4] = {0};
    return basalt_bnns_matmul_f32_f16(a, b, c, 1, 4, 4) == 0
        && memcmp(a, c, sizeof a) == 0;
}

bool basalt_bnns_available(void) {
    const float a = 2.0f, b = 3.0f;
    float c = 0.0f;
    if (basalt_bnns_matmul_f32(&a, &b, &c, 1, 1, 1) != 0 || c != 6.0f) return false;
    // Also verify BNNS fp16 linkage since fp16 dense GEMM still routes through BNNSMatMul.
    const _Float16 ah = 2.0f16, bh = 3.0f16;
    float ch = 0.0f;
    if (basalt_bnns_matmul_f16(&ah, &bh, &ch, 1, 1, 1) != 0) return false;
    return ch == 6.0f;
}

#pragma clang diagnostic pop
