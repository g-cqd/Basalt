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

/* -------------------------------------------------------------------------
 * Apple M2 / M3 AMX Extended Shaders (BF16 MATFP & GENLUT Fused Q4)
 * -------------------------------------------------------------------------
 * Verified on both Apple M2 Pro (macOS 27.2 26B123) and Apple M3 (macOS 27.2.1 26B131):
 *   - `matfp` mode 1 (`1 << 42`): native 32×32 BF16 × BF16 -> FP32 outer product
 *     (2,048 FLOPs/instruction, identical Z-register layout to FP16 -> FP32).
 *   - `genlut` mode 12 (`12 << 53`): in-register 4-bit nibble -> 16-bit LUT expansion
 *     (32 FP16/BF16 weights per instruction from 16 packed bytes, zero CPU unpack).
 *   - `genlut` mode 13 (`13 << 53`): in-register 4-bit nibble -> 8-bit LUT expansion
 *     (64 signed INT8 weights per instruction from 32 packed bytes -> feeds `matint`
 *     16×64 `s8->s32` at 4× lower DRAM weight traffic, 2.9× faster on cold-DRAM decode). */

/// Runtime hardware probe for AMX BF16 `matfp` (mode 1) — Apple M2/M3+ (absent on M1).
bool camx_has_bf16(void);

/// Runtime hardware probe for AMX `genlut` (op 22, modes 12/13) — verified on Apple M1, M2 Pro, and M3!
bool camx_has_genlut(void);

/// Convenience probe returning true iff both BF16 `matfp` and `genlut` are supported.
bool camx_has_bf16_and_genlut(void);

/// Pack row-major `[N, K]` BF16 weights (`uint16_t` bit pattern) into AMX 32-lane panels.
void amx_pack_bf16_bt(const uint16_t *W, void *dst, int N, int K, int ldw);

/// Native AMX BF16 × BF16 -> FP32 GEMM (`C[M, N] = A[M, K] @ W[N, K]^T`) using `matfp` mode 1.
int amx_gemm_bf16_bt(const uint16_t *A, const uint16_t *W, float *C,
                     int M, int N, int K, int lda, int ldw, int ldc);

int amx_gemm_bf16_packed_bt(const uint16_t *A, const void *Wp, float *C,
                            int M, int N, int K, int lda, int ldc);

/// Packed byte size for Q4 weights feeding AMX `genlut` mode 13 + `matint` s8->s32 (`64`-col panels).
size_t amx_packed_q4_int8_b_bytes(int N, int K);

/// Pack row-major `[N, K]` 4-bit weights (packed 2 nibbles/byte: lo=even col, hi=odd col, `ldw` bytes/row)
/// into AMX 64-lane panels (32 bytes per K-step, aligned for 128-byte `ldx` + `genlut` mode 13).
void amx_pack_q4_int8_bt(const uint8_t *W4, void *dst, int N, int K, int ldw_bytes);

/// Fused AMX `genlut` (mode 13) + `matint` (`s8 -> s32`) Q4 × INT8 -> INT32 GEMM.
/// `lut16` maps 4-bit index `0..15` -> signed `int8_t` (e.g. `[-8..+7]` for symmetric Q4_0, or
/// `[0..7, -8..-1]` for two's complement). Pass NULL to use default symmetric `[-8..+7]`.
int amx_gemm_q4_int8_packed_bt(const int8_t *A, const void *Wp4, const int8_t *lut16,
                               int32_t *C, int M, int N, int K, int lda, int ldc);

#endif
