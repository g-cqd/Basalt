// The Apple matrix coprocessor, in one header.
//
// **Why this is C and not Swift.** Swift cannot emit an AMX instruction. There
// is no intrinsic, inline assembly is not a Swift language feature, and the
// words sit in AArch64 *reserved* encoding space, so they have to be emitted as
// `.word` from a C or assembly translation unit. That is a property of the
// language and the ISA, not a preference: the kernel lives here and only the
// capability declaration and the scheduling live in Swift.
//
// ENCODING SOURCE: reverse-engineered by Peter Cawley, https://github.com/corsix/amx
// (MIT licence, Copyright (c) 2022 Peter Cawley). The word layout
//     instruction = 0x00201000 | (op << 5) | operand
// and the two emission macros in the implementation are his.
//
// The kernel below is lifted from a program that re-derived every semantic
// claim by experiment on this machine (MacBookPro17,1 / Apple M1 / T8103, macOS
// 27.0 build 26A5388g, unentitled uid 501, SIP on) and passed 42 of 42
// self-checks against a double-precision reference. Those self-checks are ported
// to `Tests/BasaltAMXTests` rather than left behind, because a lifted kernel
// with its evidence left in another directory is a kernel nobody can change.
//
// **The precision correction, recorded because the wrong number is the famous
// one.** The 3046 GFLOP/s figure quoted for AMX fp16 is the *fp16-accumulate*
// operation (`fma16`), and it is numerically unusable: `2049 + 1.0` returns
// `2048.0`. Everything here uses `matfp` datatype mode 3, which is
// f16*f16 -> **f32**, one 32x32 fp32 accumulator tile spread across all 64 rows
// of Z. The array issues 1024 multiply-accumulates per slot whatever the input
// precision, so fp32 accumulation costs exactly 2x and there is no way to buy
// it back. The usable ceiling is the fp32-accumulate path.
//
// ### The threading rule, which is correctness and not tuning
//
//   * The enable bit is **per thread**. `set` on one thread does nothing for
//     another, and an AMX instruction on a thread that never set it takes
//     SIGILL. Both halves were demonstrated on this machine.
//   * The enable bit is a **state transition, not a flag**. `set` on a thread
//     that is already enabled takes SIGILL, and so does `clr` on a thread that
//     is not. Established here, and it is the reason nothing outside this file
//     may touch it: an "enable it once for the worker's lifetime" arrangement
//     traps on the first kernel, because the kernel brackets its own.
//   * Therefore: never bracket AMX work inside a Swift `async` function. An
//     `await` can resume the continuation on a different cooperative-pool
//     thread, which has no enable bit, and the next matrix instruction traps.
//     The Swift side answers this with a dedicated pinned `Thread` and a
//     noncopyable token that cannot be produced anywhere else.
//   * The block is **per cluster**, not per core. Aggregate throughput measured
//     1.2x at two threads and *0.42x at eight*; the E-cluster's block measured
//     about 8.9x weaker than the P-cluster's. One worker per performance
//     cluster is the whole of the parallelism story.
//
// The consequence for this header's surface: there is no `enable`/`disable`
// pair. Every entry point below brackets its own `set` and `clr` around one
// synchronous call, so the enable bit never outlives a call and no caller can
// leave a thread in a state that traps the next one.

#ifndef CBASALT_AMX_H
#define CBASALT_AMX_H

#include <stdbool.h>
#include <stddef.h>

/// Whether this machine has the coprocessor.
///
/// Probed by executing `set` then `clr` under a temporary `SIGILL` handler and
/// catching the trap, because there is no `sysctl` for a coprocessor Apple does
/// not document. The probe runs exactly once per process, restores whatever
/// handler was installed before it, and caches its answer, so it is safe to call
/// from any thread and at any time.
///
/// An M4 and later have no AMX at all — it was replaced by SME, and the two are
/// mutually exclusive — so this returning `false` is an ordinary outcome rather
/// than a fault.
bool camx_available(void);

/// Bytes needed to hold a packed `N` x `K` operand.
///
/// **The destination must be 128-byte aligned.** That is a hardware requirement
/// and not a preference: the kernel loads the panels with the "two registers at
/// once" form of `ldx`/`ldy`, and a 32-byte-aligned buffer produces
/// `EXC_ARM_DA_ALIGN` — a bus error, not a wrong answer. `aligned_alloc(128, …)`
/// satisfies it; the storage behind a Swift `Array` does not.
///
/// The same figure for both packing orientations: the packed form is
/// `ceil(N/32)` panels of `roundUp(K, 8)` rows of 32 fp16 lanes, whichever
/// source layout it was built from.
size_t amx_packed_operand_bytes(int N, int K);

// MARK: - C = A * B, the lifted reference orientation
//
// `A` is `M` rows of `K`, `B` is `K` rows of `N`, both row-major fp16; `C` is
// `M` rows of `N` fp32. This is the orientation the reference program verified
// and the one the ported self-checks exercise. It is *not* the orientation this
// package's weights are stored in — see the `_bt` family below.

/// `C = A * B`, packing both operands inside the call.
///
/// - Returns: 0 on success, non-zero if the packing scratch could not be
///   allocated. A library may not `exit`, which is the one behavioural change
///   from the program this was lifted from.
int amx_gemm_fp16(const _Float16 *A, const _Float16 *B, float *C,
                  int M, int N, int K, int lda, int ldb, int ldc);

/// Packs `B` (`K` rows of `N`) into `dst`, which must be at least
/// ``amx_packed_operand_bytes`` long.
void amx_pack_b(const _Float16 *B, void *dst, int N, int K, int ldb);

/// `C = A * Bp` where `Bp` was produced by ``amx_pack_b``.
///
/// - Returns: 0 on success, non-zero if the scratch for `A` could not be
///   allocated.
int amx_gemm_fp16_packed_b(const _Float16 *A, const void *Bp, float *C,
                           int M, int N, int K, int lda, int ldc);

// MARK: - C = A * Wt, this package's orientation
//
// `W` is `N` rows of `K` row-major — one row per output feature, holding every
// input weight for it — which is how both GGUF and safetensors store a linear
// layer and what `MatrixMultiplyRequest` documents. The reduction then walks
// contiguous bytes on *both* operands, which is the only layout a decode GEMV
// can stream at full bandwidth in.
//
// The packed form is byte-identical to the one above; only the gather differs,
// and it is the same transposing gather the A packer already does. See the
// implementation for why `amx_pack_b` could not be reused.

/// Packs `W` (`N` rows of `K`) into `dst` for the transposed product.
void amx_pack_bt(const _Float16 *W, void *dst, int N, int K, int ldw);

/// `C = A * Wt`, packing both operands inside the call.
///
/// - Returns: 0 on success, non-zero if the packing scratch could not be
///   allocated.
int amx_gemm_fp16_bt(const _Float16 *A, const _Float16 *W, float *C,
                     int M, int N, int K, int lda, int ldw, int ldc);

/// `C = A * Wt` where `Wp` was produced by ``amx_pack_bt``.
///
/// This is the entry point an inference engine wants: the weight matrix is
/// packed once when the model loads and every token reuses it, so only the
/// activation panel is packed per call.
///
/// - Returns: 0 on success, non-zero if the scratch for `A` could not be
///   allocated.
int amx_gemm_fp16_packed_bt(const _Float16 *A, const void *Wp, float *C,
                            int M, int N, int K, int lda, int ldc);

#endif
