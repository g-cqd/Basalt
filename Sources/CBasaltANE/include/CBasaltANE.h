// Bridges four private Objective-C classes undeclared in any SDK via dlopen/objc_getClass/objc_msgSend; C rather than Swift because their lifetimes must be managed as one unit and ARC does not do that for object pointers held in a malloc'd C struct.

#ifndef CBASALT_ANE_H
#define CBASALT_ANE_H

#include <stddef.h>
#include <stdint.h>

typedef struct BasaltANEModel BasaltANEModel;

/// 0 available, 1 framework failed to load, 2 a required class is missing, 3 no neural engine device present.
int32_t basalt_ane_probe(void);

const char *basalt_ane_probe_detail(void);

/// Also writes the MIL text/weights to disk under the model's `hexStringIdentifier`, because the compiler rejects an in-memory descriptor with no on-disk bundle (`verifyBundleAtPath: invalid model`).
BasaltANEModel *basalt_ane_model_create(
    const char *mil_text, size_t mil_length,
    const void *weights, size_t weights_length,
    const size_t *input_bytes, int32_t input_count,
    const size_t *output_bytes, int32_t output_count,
    char *error, size_t error_capacity);

/// `row_stride` (bytes between rows) must be >= `row_bytes` (bytes of real data per row).
int32_t basalt_ane_model_write_input(
    BasaltANEModel *model, int32_t index, const void *source,
    size_t row_bytes, size_t row_stride, size_t row_count);

/// Same geometry as `basalt_ane_model_write_input`; reading a padded surface densely returns plausible, wrong numbers.
int32_t basalt_ane_model_read_output(
    BasaltANEModel *model, int32_t index, void *destination,
    size_t row_bytes, size_t row_stride, size_t row_count);

/// Not thread-safe (one model, one caller at a time); the Swift wrapper holds a mutex over this call.
int32_t basalt_ane_model_evaluate(BasaltANEModel *model, char *error, size_t error_capacity);

/// Whether `model` mapped its IOSurfaces for `_ANEClient` direct evaluation (`doEvaluateDirectWithModel:`) rather than XPC.
int32_t basalt_ane_model_uses_direct_evaluate(const BasaltANEModel *model);

/// Page-aligned base address and allocation size of an input (`is_output == 0`) or output (`is_output != 0`) IOSurface,
/// enabling zero-copy `MTLDevice.makeBuffer(bytesNoCopy:length:options:.storageModeShared, deallocator: nil)` sharing between Metal and ANE!
void *basalt_ane_model_surface_base(const BasaltANEModel *model, int32_t is_output, int32_t index, size_t *out_alloc_size);

/// Hardware-synchronized Metal↔ANE shared event pair (backed by `IOSurfaceSharedEvent` + `MTLSharedEvent`).
typedef struct BasaltANESharedEventPair BasaltANESharedEventPair;

/// Creates a hardware shared event pair:
/// - `waitEvent`: Metal GPU signals this event (`encodeSignalEvent:value:`) when inputs are ready; ANE waits in firmware before executing.
/// - `signalEvent`: ANE signals this event in firmware upon completion (`eventType = 0`); Metal GPU waits (`encodeWaitForEvent:value:`) before reading outputs.
/// `mtl_device` is a bridged `id<MTLDevice>`. Returns NULL if shared-event bridging is unsupported on this OS build.
BasaltANESharedEventPair *basalt_ane_shared_event_pair_create(void *mtl_device);

/// Returns a retained-unowned bridged `id<MTLSharedEvent>` for GPU signaling (input ready -> ANE wait).
void *basalt_ane_shared_event_wait_metal(const BasaltANESharedEventPair *pair);

/// Returns a retained-unowned bridged `id<MTLSharedEvent>` for GPU waiting (ANE done -> GPU read).
void *basalt_ane_shared_event_signal_metal(const BasaltANESharedEventPair *pair);

/// Submits an asynchronous hardware-ordered ANE direct evaluation:
/// ANE waits in firmware for `waitEvent >= wait_value`, executes on its mapped IOSurfaces, and signals
/// `signalEvent = signal_value` in firmware (with a non-NULL completion block attached to avoid firmware crash).
/// Returns 0 on successful enqueue; non-zero on failure.
int32_t basalt_ane_model_evaluate_async_events(
    BasaltANEModel *model,
    BasaltANESharedEventPair *pair,
    uint64_t wait_value,
    uint64_t signal_value,
    char *error,
    size_t error_capacity);

/// Waits up to `timeout_ms` milliseconds for the last submitted async event evaluation to finish its completion callback.
/// Returns 0 if completed, 1 if timed out.
int32_t basalt_ane_shared_event_wait_completion(BasaltANESharedEventPair *pair, uint64_t timeout_ms);

void basalt_ane_shared_event_pair_destroy(BasaltANESharedEventPair *pair);

void basalt_ane_model_destroy(BasaltANEModel *model);

/* -------------------------------------------------------------------------
 * Native ARM64 NEON HWX Compiler & Precompiled Direct Loader (h14g / h15g)
 * -------------------------------------------------------------------------
 * Verified on Apple M2 Pro (`h14s`, macOS 27.2 26B123) and Apple M3 (`h15g`,
 * macOS 27.2.1 26B131). Emits 0xBEEFFACE HWX Mach-O binaries directly from
 * row-major weights using ARM64 NEON SIMD transposes (zero Apple ANECCompile,
 * zero MIL text) and loads via `_ANEClient` with `kANEFPerformanceStatsMask = 0x7f`
 * and direct IOSurface mapping (`doEvaluateDirectWithModel:`). */

enum {
    BASALT_ANE_ARCH_UNKNOWN = 0,
    BASALT_ANE_ARCH_H14G    = 5, /* Apple M2 family (h14g / h14s / h14c) */
    BASALT_ANE_ARCH_H15G    = 6  /* Apple M3 family (h15g / h15s / h15c) */
};

enum {
    BASALT_ANE_WEIGHT_FP16 = 0,
    BASALT_ANE_WEIGHT_INT8 = 1,
    BASALT_ANE_WEIGHT_INT4 = 2
};

enum {
    BASALT_ANE_ACT_NONE       = 0,
    BASALT_ANE_ACT_RELU       = 1,
    BASALT_ANE_ACT_SIGMOID    = 2,
    BASALT_ANE_ACT_TANH       = 3,
    BASALT_ANE_ACT_SILU       = 4,
    BASALT_ANE_ACT_CUSTOM_LUT = 5
};

/// Probes the live ANE hardware architecture via `_ANEDeviceInfo.aneSubTypeAndVariant`.
/// Returns `BASALT_ANE_ARCH_H14G` (5), `BASALT_ANE_ARCH_H15G` (6), or `BASALT_ANE_ARCH_UNKNOWN` (0).
int32_t basalt_ane_hwx_host_arch(void);

/// Runtime probe verifying that precompiled HWX loading (`kANEFModelPreCompiled` +
/// `kANEFPerformanceStatsMask = 0x7f`) is actually permitted on this host architecture & OS build.
/// Returns 1 on verified hosts (e.g. M2 Pro `h14s` 26B123, M3 `h15g` 26B131) and 0 on hosts where
/// `aned` refuses precompiled loads (e.g. M1 `h13g` 26C5035r returns code 57 / stage 4).
int32_t basalt_ane_hwx_precompiled_supported(void);

/// Compiles an arbitrary MIL program + weights blob to a raw HWX binary via `ANECCompile`
/// (targeting the host architecture `h14g`/`h15g`) so the resulting HWX can be cached on disk
/// and reloaded in milliseconds via `basalt_ane_model_create_hwx`.
/// Caller must `free(*out_hwx)` on success (return value 0).
int32_t basalt_ane_compile_mil_to_hwx(
    const char *mil_text, size_t mil_length,
    const void *weights, size_t weights_length,
    uint8_t **out_hwx, size_t *out_hwx_length,
    char *error, size_t error_capacity);

/// NEON-accelerated FP32 row-major `[tokens, width]` -> FP16 channel-first `[width, tokens]` transpose.
void basalt_ane_neon_f32_to_f16_transpose(
    const float *src_row_major, uint16_t *dst_channel_first, int32_t width, int32_t tokens);

/// NEON-accelerated FP16 channel-first `[width, tokens]` -> FP32 row-major `[tokens, width]` transpose.
void basalt_ane_neon_f16_to_f32_transpose(
    const uint16_t *src_channel_first, float *dst_row_major, int32_t width, int32_t tokens);

/// Upper-bound byte size required for `basalt_ane_hwx_compile_dense` output buffer.
size_t basalt_ane_hwx_estimate_bytes(
    int32_t cin, int32_t cout, int32_t sequence, int32_t weight_format, int32_t activation);

/// Compiles a dense linear / 1x1-conv shader directly to ANE HWX bytes using ARM64 NEON SIMD.
/// `arch`: `BASALT_ANE_ARCH_H14G` or `BASALT_ANE_ARCH_H15G` (pass 0 to auto-select host arch).
/// `weights`: row-major `[cout, cin]` fp16 (`uint16_t`), `int8_t`, or packed two's-complement `int4`
/// (lo nibble = even col, hi nibble = odd col).
/// `scales_f16`: `cout` per-output-channel fp16 scales (required for INT8/INT4, ignored for FP16).
/// `custom_lut128`: 128-byte ANE LUT (required only for `BASALT_ANE_ACT_CUSTOM_LUT`).
/// Returns 0 on success and writes exact byte count to `*out_bytes`.
int32_t basalt_ane_hwx_compile_dense(
    int32_t arch, int32_t cin, int32_t cout, int32_t sequence,
    int32_t weight_format, int32_t activation,
    const void *weights, const uint16_t *scales_f16, const uint8_t *custom_lut128,
    uint8_t *out_buffer, size_t out_capacity, size_t *out_bytes);

/// Loads a precompiled HWX binary directly into `aned` via `_ANEModel` + `_ANEClient`
/// (`kANEFModelPreCompiled` + `kANEFPerformanceStatsMask = 0x7f`) with zero Apple MIL compilation
/// and maps its IOSurfaces for `doEvaluateDirectWithModel:`.
/// The returned `BasaltANEModel *` is fully compatible with `basalt_ane_model_write_input`,
/// `basalt_ane_model_read_output`, `basalt_ane_model_evaluate`, `basalt_ane_model_surface_base`,
/// `basalt_ane_model_evaluate_async_events`, and `basalt_ane_model_destroy`.
BasaltANEModel *basalt_ane_model_create_hwx(
    const uint8_t *hwx_bytes, size_t hwx_length,
    const size_t *input_bytes, int32_t input_count,
    const size_t *output_bytes, int32_t output_count,
    char *error, size_t error_capacity);

#endif  // CBASALT_ANE_H
