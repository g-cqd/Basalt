// Encoding reverse-engineered by Peter Cawley, https://github.com/corsix/amx (MIT licence, Copyright (c) 2022 Peter Cawley).

// C, not Swift: AMX words are reserved AArch64 encoding with no Swift intrinsic. Precision: fp16-accumulate is numerically unusable (`2049 + 1.0` = `2048.0`), so everything here accumulates fp32 at 2x the cost. Threading: the enable bit is per thread and a state transition, not a flag — double-`set` or `clr`-when-disabled both take SIGILL — so every entry point below brackets its own `set`/`clr` and none of this may cross an `await`. Every GEMM function returns 0 on success, non-zero only if it could not allocate its packing scratch. Packed operands must be 128-byte aligned (misaligned `ldx`/`ldy` takes `EXC_ARM_DA_ALIGN`, a bus error) and are `ceil(N/32)` panels of `roundUp(K, 8)` rows of 32 fp16 lanes; `W`/weights are `N` rows of `K` row-major (one row per output feature, as GGUF and safetensors store a linear layer), so the `_bt` family below reduces over contiguous bytes on both operands.

#ifndef CBASALT_AMX_H
#define CBASALT_AMX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool camx_available(void);

size_t amx_packed_operand_bytes(int N, int K);

int amx_gemm_fp16(const _Float16 *A, const _Float16 *B, float *C,
                  int M, int N, int K, int lda, int ldb, int ldc);

void amx_pack_b(const _Float16 *B, void *dst, int N, int K, int ldb);

int amx_gemm_fp16_packed_b(const _Float16 *A, const void *Bp, float *C,
                           int M, int N, int K, int lda, int ldc);

void amx_pack_bt(const _Float16 *W, void *dst, int N, int K, int ldw);

int amx_gemm_fp16_bt(const _Float16 *A, const _Float16 *W, float *C,
                     int M, int N, int K, int lda, int ldw, int ldc);

int amx_gemm_fp16_packed_bt(const _Float16 *A, const void *Wp, float *C,
                            int M, int N, int K, int lda, int ldc);

/* Hardware-verified signed `int8 × int8 -> int32` outer-product GEMM on Apple AMX (`matint` op 20,
   encoding `0x8004280004000000`, `16 × 64` int32 tile per cycle = 1,024 int8 MACs/instruction).
   Exact integer accumulation with zero rounding; serves both quantized W8A8 GEMM and Ozaki-II RNS
   modular GEMM emulation (Mazumder, Calotoiu & Hoefler, arXiv:2609.37693). */
size_t amx_packed_int8_b_bytes(int N, int K);

void amx_pack_int8_bt(const int8_t *W, void *dst, int N, int K, int ldw);

int amx_gemm_int8_bt(const int8_t *A, const int8_t *W, int32_t *C,
                     int M, int N, int K, int lda, int ldw, int ldc);

int amx_gemm_int8_packed_bt(const int8_t *A, const void *Wp, int32_t *C,
                            int M, int N, int K, int lda, int ldc);

#endif
