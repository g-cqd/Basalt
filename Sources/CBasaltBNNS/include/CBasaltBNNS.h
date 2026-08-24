// BNNS matrix multiplication, in one header.
//
// **Why this is C when the API is public and importable.** `BNNSMatMul` is
// `__API_DEPRECATED("Use BNNSGraph* APIs", macos(13.0, 15.0))`. This package
// builds with warnings as errors, and Swift only suppresses a deprecation
// diagnostic inside a declaration that is *itself* deprecated — so the
// suppression is viral: the wrapper, its caller, and the public method above it
// would all have to be marked deprecated to compile, which would tell every
// client of this package something false about their own code. A translation
// unit that turns the diagnostic off at the one place it is actually true is the
// smaller lie, and it costs fifty lines.
//
// Rewriting against `BNNSGraph` would avoid the deprecation honestly, and is a
// much larger piece of work: a graph has to be built, compiled and cached per
// shape, which is a different execution model from a direct call and would land
// this backend in the same "compile per shape" territory as MPSGraph. That is
// worth doing when the deprecation becomes a removal. It is not worth doing to
// silence a warning.
//
// **Why BNNS and not BLAS.** There is no fp16 GEMM in Accelerate's BLAS on this
// build: `cblas_hgemm` does not exist — not deprecated, not stubbed, *absent*,
// with zero hits in the exported symbol list. `sgemm` is the only BLAS matrix
// multiply, and it is fp32. So BNNS is not a stylistic choice over `cblas`; it
// is the only public route to an fp16 matrix multiply, and it reaches the same
// coprocessor underneath.
//
// The one convention worth stating: both entry points compute `C = A * Bt`, the
// orientation `MatrixMultiplyRequest` documents, with `A` `m` rows of `k` and
// `B` `n` rows of `k`, both row-major and contiguous, and `C` `m` rows of `n` in
// fp32. `B` is passed untransposed and BNNS is told to transpose it, so nothing
// here ever moves a weight matrix in memory.

#ifndef CBASALT_BNNS_H
#define CBASALT_BNNS_H

#include <stdbool.h>

/// Whether `BNNSMatMul` is present and answers.
///
/// Probed by performing a 1x1x1 multiply and checking both the status and the
/// value, rather than by testing for a symbol: this is a *deprecated* entry
/// point, and the failure mode a deprecation eventually produces is a function
/// that still links and returns an error. Costs microseconds, once.
bool basalt_bnns_available(void);

/// `C = A * Bt` in fp32.
///
/// - Returns: 0 on success, the BNNS status otherwise.
int basalt_bnns_matmul_f32(const float *A, const float *B, float *C, int m, int n, int k);

/// `C = A * Bt` with fp16 operands and an fp32 result.
///
/// The mixed form is deliberate and was verified rather than assumed: summing
/// 2048 + 2047 ones through this path returns exactly 4095, so the accumulator
/// is fp32. An fp16 *result* would round every output to about three decimal
/// digits, which is precision thrown away at the last step for nothing.
///
/// - Returns: 0 on success, the BNNS status otherwise.
int basalt_bnns_matmul_f16(const _Float16 *A, const _Float16 *B, float *C, int m, int n, int k);

#endif
