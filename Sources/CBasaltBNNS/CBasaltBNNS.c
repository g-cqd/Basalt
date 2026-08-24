#include "include/CBasaltBNNS.h"

// The whole point of this translation unit: the deprecation is acknowledged
// here, once, instead of being propagated into Swift as an `@available` marker
// that every caller would inherit. See the header for why `BNNSGraph` is the
// right answer later and the wrong answer now.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#include <Accelerate/Accelerate.h>
#include <stddef.h>
#include <string.h>

/// A row-major matrix of `rows` x `columns`, contiguous.
///
/// `BNNSDataLayoutRowMajorMatrix` numbers its extents innermost-first — `size[0]`
/// is the column count and `size[1]` the row count — which is the same order
/// `TensorShape` uses, so a shape crosses this boundary unreversed.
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

/// `C = A * Bt`, with `A` `m` x `k`, `B` `n` x `k` and `C` `m` x `n`.
///
/// `transB` is true and `transA` is false, so BNNS reads the weight matrix in
/// the layout the model file already stores it in and no operand is copied.
static int matmul(BNNSDataType operandType, const void *A, const void *B, float *C,
                  int m, int n, int k) {
    BNNSNDArrayDescriptor a = matrix(operandType, m, k, (void *)(uintptr_t)A);
    BNNSNDArrayDescriptor b = matrix(operandType, n, k, (void *)(uintptr_t)B);
    BNNSNDArrayDescriptor c = matrix(BNNSDataTypeFloat32, m, n, C);
    return BNNSMatMul(false, true, 1.0f, &a, &b, &c, NULL, NULL);
}

int basalt_bnns_matmul_f32(const float *A, const float *B, float *C, int m, int n, int k) {
    return matmul(BNNSDataTypeFloat32, A, B, C, m, n, k);
}

int basalt_bnns_matmul_f16(const _Float16 *A, const _Float16 *B, float *C, int m, int n,
                           int k) {
    return matmul(BNNSDataTypeFloat16, A, B, C, m, n, k);
}

bool basalt_bnns_available(void) {
    const float a = 2.0f, b = 3.0f;
    float c = 0.0f;
    if (basalt_bnns_matmul_f32(&a, &b, &c, 1, 1, 1) != 0) return false;
    /* The value is checked as well as the status, because the failure a
       deprecation eventually produces is a call that succeeds and does nothing. */
    return c == 6.0f;
}

#pragma clang diagnostic pop
