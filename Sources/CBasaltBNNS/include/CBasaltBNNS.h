// Both entry points compute `C = A * Bt`: `A` is `m` rows of `k`, `B` is `n` rows of `k` passed untransposed (BNNS transposes it internally), both row-major/contiguous, `C` is `m` rows of `n` in fp32.

#ifndef CBASALT_BNNS_H
#define CBASALT_BNNS_H

#include <stdbool.h>

bool basalt_bnns_available(void);

int basalt_bnns_matmul_f32(const float *A, const float *B, float *C, int m, int n, int k);

int basalt_bnns_matmul_f16(const _Float16 *A, const _Float16 *B, float *C, int m, int n, int k);

#endif
