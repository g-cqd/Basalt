// Hardware-verified signed `int8 × int8 -> int32` AMX microkernel (`matint` op 20,
// flags `0x8004280004000000`, `16 × 64` int32 tile = 1,024 int8 MACs/instruction).
// Powers both quantized W8A8 GEMM and Ozaki-II RNS exact-accumulation modular GEMM
// (Mazumder, Calotoiu & Hoefler, arXiv:2609.37693).

#include "include/CBasaltAMX.h"

#include <arm_neon.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AMX_NOP_OP_IMM5(op, imm5) \
    __asm("nop\nnop\nnop\n.word (0x201000 + (%0 << 5) + %1)" : : "i"(op), "i"(imm5) : "memory")
#define AMX_OP_GPR(op, gpr)                                                    \
    __asm(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))"              \
          :                                                                    \
          : "i"(op), "r"((uint64_t)(gpr))                                      \
          : "memory")

#define LDX(g) AMX_OP_GPR(0, g)
#define LDY(g) AMX_OP_GPR(1, g)
#define LDZ(g) AMX_OP_GPR(4, g)
#define STZ(g) AMX_OP_GPR(5, g)
#define MATINT(g) AMX_OP_GPR(20, g)
#define AMX_SET() AMX_NOP_OP_IMM5(17, 0)
#define AMX_CLR() AMX_NOP_OP_IMM5(17, 1)

#define LDMUL (1ull << 62)
#define MATINT_S8_S32 ((1ull << 63) | (1ull << 50) | (10ull << 42) | (1ull << 26))

static const uint8_t amx_i8_zero[128] __attribute__((aligned(128))) = { 0 };

static void *amx_i8_alloc(size_t n) { return aligned_alloc(128, (n + 127) & ~(size_t)127); }

/* Packs `A` (`M × K` row-major, stride `lda`) into `Mt = ceil(M/16)` panels of `(Kp/4)` 64-byte Y vectors:
   `Ap[it][k4][4*i + r] = A[(it*16 + i)*lda + k4*4 + r]` (`i in 0..15`, `r in 0..3`).
   Because each row `i` contributes 4 consecutive K bytes `u32`, packing is a straight 32-bit gather! */
static void pack_a_i8(const int8_t *A, int8_t *Ap, int M, int K, int lda, int Mt, int Kp) {
    int k4Count = Kp / 4;
    for (int it = 0; it < Mt; it++) {
        int32_t *dst32 = (int32_t *)(Ap + (size_t)it * Kp * 16);
        int i0 = it * 16;
        for (int k4 = 0; k4 < k4Count; k4++) {
            int k0 = k4 * 4;
            int32_t *vec = dst32 + (size_t)k4 * 16;
            if (i0 + 16 <= M && k0 + 4 <= K) {
                for (int i = 0; i < 16; i++) {
                    int32_t word;
                    memcpy(&word, A + (size_t)(i0 + i) * lda + k0, 4);
                    vec[i] = word;
                }
            } else {
                for (int i = 0; i < 16; i++) {
                    int8_t bytes[4] = { 0, 0, 0, 0 };
                    if (i0 + i < M) {
                        for (int r = 0; r < 4 && k0 + r < K; r++) {
                            bytes[r] = A[(size_t)(i0 + i) * lda + k0 + r];
                        }
                    }
                    int32_t word;
                    memcpy(&word, bytes, 4);
                    vec[i] = word;
                }
            }
        }
    }
}

/* Packs `W` (`N × K` row-major, stride `ldw`, representing `B = W^T`) into `Nt = ceil(N/64)` panels
   of `Kp` 64-byte X vectors: `Wp[jt][k][j] = W[(jt*64 + j)*ldw + k]`.
   Uses NEON 8×8 byte transpose (`vtrn`) on interior 8×8 tiles for memory-bandwidth saturation. */
static inline void t8x8_u8(const uint8_t *s, int ss, uint8_t *d, int ds) {
    uint8x8_t a0 = vld1_u8(s + 0 * ss), a1 = vld1_u8(s + 1 * ss);
    uint8x8_t a2 = vld1_u8(s + 2 * ss), a3 = vld1_u8(s + 3 * ss);
    uint8x8_t a4 = vld1_u8(s + 4 * ss), a5 = vld1_u8(s + 5 * ss);
    uint8x8_t a6 = vld1_u8(s + 6 * ss), a7 = vld1_u8(s + 7 * ss);
    uint8x8_t b0 = vtrn1_u8(a0, a1), b1 = vtrn2_u8(a0, a1);
    uint8x8_t b2 = vtrn1_u8(a2, a3), b3 = vtrn2_u8(a2, a3);
    uint8x8_t b4 = vtrn1_u8(a4, a5), b5 = vtrn2_u8(a4, a5);
    uint8x8_t b6 = vtrn1_u8(a6, a7), b7 = vtrn2_u8(a6, a7);
    uint16x4_t c0 = vtrn1_u16(vreinterpret_u16_u8(b0), vreinterpret_u16_u8(b2));
    uint16x4_t c1 = vtrn1_u16(vreinterpret_u16_u8(b1), vreinterpret_u16_u8(b3));
    uint16x4_t c2 = vtrn2_u16(vreinterpret_u16_u8(b0), vreinterpret_u16_u8(b2));
    uint16x4_t c3 = vtrn2_u16(vreinterpret_u16_u8(b1), vreinterpret_u16_u8(b3));
    uint16x4_t c4 = vtrn1_u16(vreinterpret_u16_u8(b4), vreinterpret_u16_u8(b6));
    uint16x4_t c5 = vtrn1_u16(vreinterpret_u16_u8(b5), vreinterpret_u16_u8(b7));
    uint16x4_t c6 = vtrn2_u16(vreinterpret_u16_u8(b4), vreinterpret_u16_u8(b6));
    uint16x4_t c7 = vtrn2_u16(vreinterpret_u16_u8(b5), vreinterpret_u16_u8(b7));
#define U32_8(v) vreinterpret_u32_u16(v)
#define ST8(row, lo, hi, f) vst1_u8(d + (row)*ds, vreinterpret_u8_u32(f(U32_8(lo), U32_8(hi))))
    ST8(0, c0, c4, vtrn1_u32); ST8(1, c1, c5, vtrn1_u32);
    ST8(2, c2, c6, vtrn1_u32); ST8(3, c3, c7, vtrn1_u32);
    ST8(4, c0, c4, vtrn2_u32); ST8(5, c1, c5, vtrn2_u32);
    ST8(6, c2, c6, vtrn2_u32); ST8(7, c3, c7, vtrn2_u32);
#undef U32_8
#undef ST8
}

static void pack_bt_i8(const int8_t *W, int8_t *Wp, int N, int K, int ldw, int Nt, int Kp) {
    uint8_t stage[64];
    for (int jt = 0; jt < Nt; jt++) {
        uint8_t *dst = (uint8_t *)Wp + (size_t)jt * Kp * 64;
        for (int j8 = 0; j8 < 8; j8++) {
            for (int k8 = 0; k8 < Kp / 8; k8++) {
                int j0 = jt * 64 + j8 * 8, k0 = k8 * 8;
                uint8_t *d = dst + (size_t)k0 * 64 + j8 * 8;
                if (j0 + 8 <= N && k0 + 8 <= K) {
                    t8x8_u8((const uint8_t *)(W + (size_t)j0 * ldw + k0), ldw, d, 64);
                } else {
                    memset(stage, 0, sizeof stage);
                    for (int r = 0; r < 8 && j0 + r < N; r++)
                        for (int c = 0; c < 8 && k0 + c < K; c++)
                            stage[r * 8 + c] = (uint8_t)W[(size_t)(j0 + r) * ldw + k0 + c];
                    t8x8_u8(stage, 8, d, 64);
                }
            }
        }
    }
}

static void gemm_int8_core(
    const int8_t *Ap, const int8_t *Wp, int32_t *C, int M, int N, int ldc, int Mt, int Nt, int Kp
) {
    int32_t ztile[1024] __attribute__((aligned(128)));
    size_t slab = (size_t)Kp * 64;
    int jg = (int)((1u << 20) / slab);
    if (jg < 1) jg = 1;
    if (jg > Nt) jg = Nt;

    AMX_SET();
    for (int jb = 0; jb < Nt; jb += jg) {
        int je = jb + jg;
        if (je > Nt) je = Nt;
        for (int it = 0; it < Mt; it++) {
            const uint8_t *a = (const uint8_t *)Ap + (size_t)it * Kp * 16;
            for (int jt = jb; jt < je; jt++) {
                const uint8_t *b = (const uint8_t *)Wp + (size_t)jt * Kp * 64;
                for (int r = 0; r < 64; r += 2)
                    LDZ((uint64_t)amx_i8_zero | LDMUL | ((uint64_t)r << 56));
                for (int k = 0; k < Kp; k += 8) {
                    const uint8_t *ya = a + (size_t)(k / 4) * 64;
                    const uint8_t *xb = b + (size_t)k * 64;
                    LDY((uint64_t)ya | LDMUL);
                    LDX((uint64_t)xb | LDMUL);
                    LDX((uint64_t)(xb + 128) | LDMUL | (2ull << 56));
                    LDX((uint64_t)(xb + 256) | LDMUL | (4ull << 56));
                    LDX((uint64_t)(xb + 384) | LDMUL | (6ull << 56));
                    MATINT(MATINT_S8_S32 | (0ull << 10) | 0ull);
                    MATINT(MATINT_S8_S32 | (64ull << 10) | 1ull);
                    MATINT(MATINT_S8_S32 | (128ull << 10) | 2ull);
                    MATINT(MATINT_S8_S32 | (192ull << 10) | 3ull);
                    MATINT(MATINT_S8_S32 | (256ull << 10) | 64ull);
                    MATINT(MATINT_S8_S32 | (320ull << 10) | 65ull);
                    MATINT(MATINT_S8_S32 | (384ull << 10) | 66ull);
                    MATINT(MATINT_S8_S32 | (448ull << 10) | 67ull);
                }
                for (int r = 0; r < 64; r += 2)
                    STZ((uint64_t)(ztile + r * 16) | LDMUL | ((uint64_t)r << 56));
                /* `matint` s8->s32 puts C[i][j] (`i in 0..15`, `j in 0..63`) in Z row
                   `(4*i + (j & 3))`, int32 lane `(j >> 2)`, so 4 Z rows weave into 64 cols via `vst4q_s32`! */
                int i0 = it * 16, j0 = jt * 64;
                int nr = M - i0; if (nr > 16) nr = 16;
                int nc = N - j0; if (nc > 64) nc = 64;
                for (int i = 0; i < nr; i++) {
                    const int32_t *r0 = ztile + (4 * i + 0) * 16;
                    const int32_t *r1 = ztile + (4 * i + 1) * 16;
                    const int32_t *r2 = ztile + (4 * i + 2) * 16;
                    const int32_t *r3 = ztile + (4 * i + 3) * 16;
                    int32_t *cr = C + (size_t)(i0 + i) * ldc + j0;
                    if (nc == 64) {
                        for (int t = 0; t < 4; t++) {
                            int32x4x4_t q;
                            q.val[0] = vld1q_s32(r0 + 4 * t);
                            q.val[1] = vld1q_s32(r1 + 4 * t);
                            q.val[2] = vld1q_s32(r2 + 4 * t);
                            q.val[3] = vld1q_s32(r3 + 4 * t);
                            vst4q_s32(cr + 16 * t, q);
                        }
                    } else {
                        for (int j = 0; j < nc; j++) {
                            const int32_t *rz = ztile + (4 * i + (j & 3)) * 16;
                            cr[j] = rz[j >> 2];
                        }
                    }
                }
            }
        }
    }
    AMX_CLR();
}

size_t amx_packed_int8_b_bytes(int N, int K) {
    return (size_t)((N + 63) / 64) * ((K + 7) & ~7) * 64;
}

void amx_pack_int8_bt(const int8_t *W, void *dst, int N, int K, int ldw) {
    pack_bt_i8(W, (int8_t *)dst, N, K, ldw, (N + 63) / 64, (K + 7) & ~7);
}

int amx_gemm_int8_bt(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K,
                     int lda, int ldw, int ldc) {
    int Mt = (M + 15) / 16, Nt = (N + 63) / 64, Kp = (K + 7) & ~7;
    int8_t *Ap = amx_i8_alloc((size_t)Mt * Kp * 16);
    int8_t *Wp = amx_i8_alloc((size_t)Nt * Kp * 64);
    if (!Ap || !Wp) { free(Ap); free(Wp); return 1; }
    pack_a_i8(A, Ap, M, K, lda, Mt, Kp);
    pack_bt_i8(W, Wp, N, K, ldw, Nt, Kp);
    gemm_int8_core(Ap, Wp, C, M, N, ldc, Mt, Nt, Kp);
    free(Ap);
    free(Wp);
    return 0;
}

int amx_gemm_int8_packed_bt(const int8_t *A, const void *Wp, int32_t *C, int M, int N, int K,
                            int lda, int ldc) {
    int Mt = (M + 15) / 16, Nt = (N + 63) / 64, Kp = (K + 7) & ~7;
    int8_t *Ap = amx_i8_alloc((size_t)Mt * Kp * 16);
    if (!Ap) return 1;
    pack_a_i8(A, Ap, M, K, lda, Mt, Kp);
    gemm_int8_core(Ap, (const int8_t *)Wp, C, M, N, ldc, Mt, Nt, Kp);
    free(Ap);
    return 0;
}
