// The fp16 GEMM microkernel: a 32x32 fp32 accumulator tile in Z via `matfp`
// datatype mode 3, K unrolled by 8.
//
// Provenance is in `include/CBasaltAMX.h`. What follows is lifted essentially
// unchanged from a program that verified every claim it makes on this machine;
// the four deviations are each marked `DEVIATION` at the site and are all
// consequences of this being a library rather than a test program.

#include "include/CBasaltAMX.h"

#include <arm_neon.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ corsix/amx */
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
#define MATFP(g) AMX_OP_GPR(21, g)
#define AMX_SET() AMX_NOP_OP_IMM5(17, 0)
#define AMX_CLR() AMX_NOP_OP_IMM5(17, 1)

#define LDMUL (1ull << 62)       /* load/store 2 registers                   */
#define MATFP_F16_F32 (3ull << 42) /* f16*f16 -> f32 outer product, 64 Z rows */

/* A 128-byte run of zeroes, used only as a source for LDZ. Never written after
   static initialisation, so concurrent readers are fine. */
static const uint8_t amx_zero[128] __attribute__((aligned(128))) = { 0 };

/* DEVIATION 1: the lifted `xalloc` called `exit(2)` when the allocator refused.
   A library may not end the process, so this returns NULL and every caller
   propagates a non-zero status. macOS `aligned_alloc` rejects a size that is not
   a multiple of the alignment, hence the round-up. */
static void *amx_alloc(size_t n) { return aligned_alloc(128, (n + 127) & ~(size_t)127); }

/* ------------------------------------------------------- availability     */
/* DEVIATION 2: the reference installed a process-wide SIGILL handler once and
   left it. Here the handler is installed, used, and put back, under a
   `pthread_once` so two threads cannot race on `sigaction`. */

static sigjmp_buf amx_probe_jump;
static volatile sig_atomic_t amx_probe_signal;
static bool amx_probe_result;
static pthread_once_t amx_probe_once = PTHREAD_ONCE_INIT;

static void amx_probe_handler(int signal_number) {
    amx_probe_signal = signal_number;
    siglongjmp(amx_probe_jump, 1);
}

static void amx_probe(void) {
    struct sigaction wanted, previous;
    memset(&wanted, 0, sizeof wanted);
    wanted.sa_handler = amx_probe_handler;
    sigemptyset(&wanted.sa_mask);
    if (sigaction(SIGILL, &wanted, &previous) != 0) {
        amx_probe_result = false;
        return;
    }
    amx_probe_signal = 0;
    /* `sigsetjmp` with a non-zero second argument saves the signal mask, which
       matters because the handler runs with SIGILL blocked and the longjmp has
       to unblock it again. */
    if (sigsetjmp(amx_probe_jump, 1) == 0) {
        AMX_SET();
        AMX_CLR();
        amx_probe_result = true;
    } else {
        amx_probe_result = false;
    }
    sigaction(SIGILL, &previous, NULL);
}

bool camx_available(void) {
    pthread_once(&amx_probe_once, amx_probe);
    return amx_probe_result;
}

/* The probe above is also the demonstration that `set` is a transition rather
   than a flag: it is safe here only because it runs on a thread that has AMX
   *disabled*, which every thread is until something enables it. A second `set`
   without an intervening `clr` takes SIGILL, which is why `AMX_SET` and
   `AMX_CLR` are not exported and appear in exactly two places — this probe and
   the microkernel's own bracket. */

/* ------------------------------------------------------- packing         */

static inline void t8x8_u16(const uint16_t *s, int ss, uint16_t *d, int ds) {
    uint16x8_t a0 = vld1q_u16(s + 0 * ss), a1 = vld1q_u16(s + 1 * ss);
    uint16x8_t a2 = vld1q_u16(s + 2 * ss), a3 = vld1q_u16(s + 3 * ss);
    uint16x8_t a4 = vld1q_u16(s + 4 * ss), a5 = vld1q_u16(s + 5 * ss);
    uint16x8_t a6 = vld1q_u16(s + 6 * ss), a7 = vld1q_u16(s + 7 * ss);
    uint16x8_t b0 = vtrn1q_u16(a0, a1), b1 = vtrn2q_u16(a0, a1);
    uint16x8_t b2 = vtrn1q_u16(a2, a3), b3 = vtrn2q_u16(a2, a3);
    uint16x8_t b4 = vtrn1q_u16(a4, a5), b5 = vtrn2q_u16(a4, a5);
    uint16x8_t b6 = vtrn1q_u16(a6, a7), b7 = vtrn2q_u16(a6, a7);
#define U32(v) vreinterpretq_u32_u16(v)
    uint32x4_t c0 = vtrn1q_u32(U32(b0), U32(b2)), c1 = vtrn1q_u32(U32(b1), U32(b3));
    uint32x4_t c2 = vtrn2q_u32(U32(b0), U32(b2)), c3 = vtrn2q_u32(U32(b1), U32(b3));
    uint32x4_t c4 = vtrn1q_u32(U32(b4), U32(b6)), c5 = vtrn1q_u32(U32(b5), U32(b7));
    uint32x4_t c6 = vtrn2q_u32(U32(b4), U32(b6)), c7 = vtrn2q_u32(U32(b5), U32(b7));
#define U64(v) vreinterpretq_u64_u32(v)
#define ST(row, lo, hi, f) vst1q_u16(d + (row)*ds, vreinterpretq_u16_u64(f(U64(lo), U64(hi))))
    ST(0, c0, c4, vtrn1q_u64); ST(1, c1, c5, vtrn1q_u64);
    ST(2, c2, c6, vtrn1q_u64); ST(3, c3, c7, vtrn1q_u64);
    ST(4, c0, c4, vtrn2q_u64); ST(5, c1, c5, vtrn2q_u64);
    ST(6, c2, c6, vtrn2q_u64); ST(7, c3, c7, vtrn2q_u64);
#undef U32
#undef U64
#undef ST
}

/* Ap[it][k][i] = A[(it*32+i)*lda + k], zero padded to Mt*32 rows and Kp cols.
   This is a *transposing* gather, which is why it also serves as the weight
   packer for the A*Wt orientation. */
static void pack_a(const _Float16 *A, _Float16 *Ap, int M, int K, int lda, int Mt, int Kp) {
    uint16_t stage[64];
    for (int it = 0; it < Mt; it++) {
        _Float16 *dst = Ap + (size_t)it * Kp * 32;
        for (int i8 = 0; i8 < 4; i8++)
            for (int k8 = 0; k8 < Kp / 8; k8++) {
                int i0 = it * 32 + i8 * 8, k0 = k8 * 8;
                uint16_t *d = (uint16_t *)dst + (size_t)k0 * 32 + i8 * 8;
                if (i0 + 8 <= M && k0 + 8 <= K) {
                    t8x8_u16((const uint16_t *)(A + (size_t)i0 * lda + k0), lda, d, 32);
                } else {
                    memset(stage, 0, sizeof stage);
                    for (int r = 0; r < 8 && i0 + r < M; r++)
                        for (int c = 0; c < 8 && k0 + c < K; c++)
                            stage[r * 8 + c] =
                                ((const uint16_t *)A)[(size_t)(i0 + r) * lda + k0 + c];
                    t8x8_u16(stage, 8, d, 32);
                }
            }
    }
}

/* Bp[jt][k][j] = B[k*ldb + jt*32 + j] — a straight copy of 32 contiguous values
   per k, which only works because B is stored K-major. */
static void pack_b(const _Float16 *B, _Float16 *Bp, int N, int K, int ldb, int Nt, int Kp) {
    for (int jt = 0; jt < Nt; jt++) {
        _Float16 *dst = Bp + (size_t)jt * Kp * 32;
        int j0 = jt * 32, nc = N - j0;
        if (nc > 32) nc = 32;
        for (int k = 0; k < Kp; k++) {
            _Float16 *d = dst + (size_t)k * 32;
            if (k < K && nc == 32) {
                memcpy(d, B + (size_t)k * ldb + j0, 64);
            } else {
                memset(d, 0, 64);
                if (k < K) memcpy(d, B + (size_t)k * ldb + j0, (size_t)nc * 2);
            }
        }
    }
}

/* ------------------------------------------------------- microkernel     */

static void gemm_core(const _Float16 *Ap, const _Float16 *Bp, float *C, int M, int N, int ldc,
                      int Mt, int Nt, int Kp) {
    float ztile[1024] __attribute__((aligned(128)));
    size_t slab = (size_t)Kp * 32 * 2;
    int jg = (int)((1u << 20) / slab);
    if (jg < 1) jg = 1;
    if (jg > Nt) jg = Nt;
    AMX_SET();
    for (int jb = 0; jb < Nt; jb += jg) {
        int je = jb + jg;
        if (je > Nt) je = Nt;
        for (int it = 0; it < Mt; it++) {
            const uint8_t *a = (const uint8_t *)(Ap + (size_t)it * Kp * 32);
            for (int jt = jb; jt < je; jt++) {
                const uint8_t *b = (const uint8_t *)(Bp + (size_t)jt * Kp * 32);
                for (int r = 0; r < 64; r += 2)
                    LDZ((uint64_t)amx_zero | LDMUL | ((uint64_t)r << 56));
                for (int k = 0; k < Kp; k += 8) {
                    const uint8_t *ya = a + (size_t)k * 64, *xb = b + (size_t)k * 64;
                    LDY((uint64_t)ya | LDMUL);
                    LDX((uint64_t)xb | LDMUL);
                    LDY((uint64_t)(ya + 128) | LDMUL | (2ull << 56));
                    LDX((uint64_t)(xb + 128) | LDMUL | (2ull << 56));
                    LDY((uint64_t)(ya + 256) | LDMUL | (4ull << 56));
                    LDX((uint64_t)(xb + 256) | LDMUL | (4ull << 56));
                    LDY((uint64_t)(ya + 384) | LDMUL | (6ull << 56));
                    LDX((uint64_t)(xb + 384) | LDMUL | (6ull << 56));
                    MATFP(MATFP_F16_F32);
                    MATFP(MATFP_F16_F32 | (64ull << 10) | 64ull);
                    MATFP(MATFP_F16_F32 | (128ull << 10) | 128ull);
                    MATFP(MATFP_F16_F32 | (192ull << 10) | 192ull);
                    MATFP(MATFP_F16_F32 | (256ull << 10) | 256ull);
                    MATFP(MATFP_F16_F32 | (320ull << 10) | 320ull);
                    MATFP(MATFP_F16_F32 | (384ull << 10) | 384ull);
                    MATFP(MATFP_F16_F32 | (448ull << 10) | 448ull);
                }
                for (int r = 0; r < 64; r += 2)
                    STZ((uint64_t)(ztile + r * 16) | LDMUL | ((uint64_t)r << 56));
                /* matfp mode 3 puts C[i][j] in Z row (2i + (j&1)), f32 lane
                   (j>>1), so the even and odd columns come back interleaved
                   across two rows and `vst2q_f32` re-weaves them. */
                int i0 = it * 32, j0 = jt * 32;
                int nr = M - i0;
                if (nr > 32) nr = 32;
                int nc = N - j0;
                if (nc > 32) nc = 32;
                for (int i = 0; i < nr; i++) {
                    const float *e = ztile + (2 * i) * 16, *o = ztile + (2 * i + 1) * 16;
                    float *cr = C + (size_t)(i0 + i) * ldc + j0;
                    if (nc == 32) {
                        for (int t = 0; t < 4; t++) {
                            float32x4x2_t p;
                            p.val[0] = vld1q_f32(e + 4 * t);
                            p.val[1] = vld1q_f32(o + 4 * t);
                            vst2q_f32(cr + 8 * t, p);
                        }
                    } else {
                        for (int j = 0; j < nc; j++) cr[j] = (j & 1) ? o[j >> 1] : e[j >> 1];
                    }
                }
            }
        }
    }
    AMX_CLR();
}

/* ------------------------------------------------------- entry points    */

size_t amx_packed_operand_bytes(int N, int K) {
    return (size_t)((N + 31) / 32) * ((K + 7) & ~7) * 32 * 2;
}

int amx_gemm_fp16(const _Float16 *A, const _Float16 *B, float *C, int M, int N, int K,
                  int lda, int ldb, int ldc) {
    int Mt = (M + 31) / 32, Nt = (N + 31) / 32, Kp = (K + 7) & ~7;
    _Float16 *Ap = amx_alloc((size_t)Mt * Kp * 32 * 2);
    _Float16 *Bp = amx_alloc((size_t)Nt * Kp * 32 * 2);
    if (!Ap || !Bp) {
        free(Ap);
        free(Bp);
        return 1;
    }
    pack_a(A, Ap, M, K, lda, Mt, Kp);
    pack_b(B, Bp, N, K, ldb, Nt, Kp);
    gemm_core(Ap, Bp, C, M, N, ldc, Mt, Nt, Kp);
    free(Ap);
    free(Bp);
    return 0;
}

void amx_pack_b(const _Float16 *B, void *dst, int N, int K, int ldb) {
    pack_b(B, (_Float16 *)dst, N, K, ldb, (N + 31) / 32, (K + 7) & ~7);
}

int amx_gemm_fp16_packed_b(const _Float16 *A, const void *Bp, float *C, int M, int N, int K,
                           int lda, int ldc) {
    int Mt = (M + 31) / 32, Nt = (N + 31) / 32, Kp = (K + 7) & ~7;
    _Float16 *Ap = amx_alloc((size_t)Mt * Kp * 32 * 2);
    if (!Ap) return 1;
    pack_a(A, Ap, M, K, lda, Mt, Kp);
    gemm_core(Ap, (const _Float16 *)Bp, C, M, N, ldc, Mt, Nt, Kp);
    free(Ap);
    return 0;
}

/* DEVIATION 3, and the one that mattered. `pack_b` cannot pack this package's
   weights. It reads `B[k*ldb + j0 .. j0+31]` — 32 values that are contiguous
   *along the output feature* — and a `MatrixMultiplyRequest` stores its weights
   as N rows of K, where those same 32 values are K apart. Reusing it produces a
   silently transposed answer.

   The fix is not a new packer. `Bp[jt][k][j]` for B = Wt is `W[(jt*32+j)*ldw+k]`,
   which is exactly what `pack_a` computes with M := N and lda := ldw — the A
   packer is already a transposing gather, NEON 8x8 tile and all. So the
   transposed orientation costs no new code and gets the same verified path. */

void amx_pack_bt(const _Float16 *W, void *dst, int N, int K, int ldw) {
    pack_a(W, (_Float16 *)dst, N, K, ldw, (N + 31) / 32, (K + 7) & ~7);
}

int amx_gemm_fp16_bt(const _Float16 *A, const _Float16 *W, float *C, int M, int N, int K,
                     int lda, int ldw, int ldc) {
    int Mt = (M + 31) / 32, Nt = (N + 31) / 32, Kp = (K + 7) & ~7;
    _Float16 *Ap = amx_alloc((size_t)Mt * Kp * 32 * 2);
    _Float16 *Wp = amx_alloc((size_t)Nt * Kp * 32 * 2);
    if (!Ap || !Wp) {
        free(Ap);
        free(Wp);
        return 1;
    }
    pack_a(A, Ap, M, K, lda, Mt, Kp);
    pack_a(W, Wp, N, K, ldw, Nt, Kp);
    gemm_core(Ap, Wp, C, M, N, ldc, Mt, Nt, Kp);
    free(Ap);
    free(Wp);
    return 0;
}

int amx_gemm_fp16_packed_bt(const _Float16 *A, const void *Wp, float *C, int M, int N, int K,
                            int lda, int ldc) {
    int Mt = (M + 31) / 32, Nt = (N + 31) / 32, Kp = (K + 7) & ~7;
    _Float16 *Ap = amx_alloc((size_t)Mt * Kp * 32 * 2);
    if (!Ap) return 1;
    pack_a(A, Ap, M, K, lda, Mt, Kp);
    gemm_core(Ap, (const _Float16 *)Wp, C, M, N, ldc, Mt, Nt, Kp);
    free(Ap);
    return 0;
}

/* DEVIATION 4: the reference's `amx_gemm_fp16` and friends returned `void` and
   the ISA-exploration halves of that program (the opcode table, the geometry
   probes, the energy sweep) are not lifted at all — they establish the encoding
   this file uses and have no place in a shipped library. What is lifted is the
   whole of PART 2's kernel path plus the SIGILL probe from PART 3. */
