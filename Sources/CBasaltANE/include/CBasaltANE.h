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

/// Retains and increments the kernel IOSurface use count for a zero-copy external consumer (e.g. Metal
/// `MTLBuffer`). Pair every non-NULL return with `basalt_ane_surface_release_use`.
void *basalt_ane_model_surface_retain_use(
    const BasaltANEModel *model, int32_t is_output, int32_t index);

/// Decrements the kernel IOSurface use count and releases the retained `IOSurfaceRef`.
void basalt_ane_surface_release_use(void *retained_surface);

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

/// Blocks up to `timeout_ms` until every in-flight async evaluation on `model` has completed its
/// ANE completion callback. Called automatically before unmapping/unloading during destroy.
int32_t basalt_ane_model_wait_idle(BasaltANEModel *model, uint64_t timeout_ms);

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
    BASALT_ANE_ARCH_H13G    = 4,  /* Apple M1 family (h13g / h13s / h13d / h13c) */
    BASALT_ANE_ARCH_H14G    = 5,  /* Apple M2 family (h14g / h14s / h14d / h14c) */
    BASALT_ANE_ARCH_H15G    = 6,  /* Apple M3 family (h15g / h15s / h15d / h15c) */
    BASALT_ANE_ARCH_H16G    = 7,  /* Apple M4 family (h16g / h16s / h16c) */
    BASALT_ANE_ARCH_H17G    = 9,  /* Apple M5 family (h17g / h17s / h17d / h17c) */
    BASALT_ANE_ARCH_H18     = 10, /* Apple A19 phone family (h18 / h18p) */
    BASALT_ANE_ARCH_H18G    = 11  /* Apple M6 / A20 dual-page HWX family (h18g / h19 / h19p) */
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
    BASALT_ANE_ACT_CUSTOM_LUT = 5,
    BASALT_ANE_ACT_GELU_TANH  = 6,
    BASALT_ANE_ACT_GELU       = 7
};

/// Probes the live ANE hardware architecture via `_ANEDeviceInfo.aneSubTypeAndVariant`.
/// Returns `BASALT_ANE_ARCH_H13G` (4) .. `BASALT_ANE_ARCH_H18G` (11), or `BASALT_ANE_ARCH_UNKNOWN` (0).
int32_t basalt_ane_hwx_host_arch(void);

/// Pure classifier mapping an ANE subtype string (e.g. `"h14s"`, `"h16g"`, `"h17s"`, `"h18g"`, `"h19p"`)
/// to its `BASALT_ANE_ARCH_*` HWX `cpusubtype` code.
int32_t basalt_ane_hwx_parse_arch(const char *subtype);

/// Returns 1 when `arch` uses the `0x0b` dual-page `__TEXT,__text` + `__RUNTIME` HWX layout (M6 `h18g` / A20 `h19`).
int32_t basalt_ane_hwx_is_dual_page(int32_t arch);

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

/// Packs a 128-byte Apple ANE asymmetric `[-8, +8]` (step 0.5) piecewise-linear FP16 activation LUT
/// from 33 FP16 knot values (`knots33_f16[i] = f(-8 + 0.5 * i)`) and linear tail extrapolation parameters
/// for use with `BASALT_ANE_ACT_CUSTOM_LUT`.
void basalt_ane_hwx_build_lut128(
    const uint16_t knots33_f16[33],
    uint16_t x_min_f16, uint16_t x_max_f16,
    uint16_t y_min_f16, uint16_t y_max_f16,
    uint16_t left_slope_f16, uint16_t left_intercept_f16,
    uint16_t right_slope_f16, uint16_t right_intercept_f16,
    uint8_t out_lut128[128]);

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

// MARK: - Espresso e5rt Chained Multi-Stage ANE Execution Stream

/// Opaque handle to an Espresso e5rt chained execution pipeline: multiple compiled MIL stages
/// encoded onto one `e5rt_execution_stream` with ping-pong `hidden` buffers, shared read-only
/// step inputs (`qcos`, `qsin`, `kcos`, `ksin`, `mask`, `slot_oh`, `slot_keep`), and
/// resident `state<>` inout buffers (zero per-stage host round-trips, one submit per token).
typedef struct BasaltE5Pipeline BasaltE5Pipeline;

/// Returns 0 when Espresso.framework exposes all required `e5rt_*` symbols on this macOS build.
int32_t basalt_e5rt_probe(void);

/// Compiles `stage_count` MIL programs (each with its own optional weight blob) via Espresso's
/// `e5rt_e5_compiler_compile` (`device_mask`: 0x4 = ANE-only, 0x5 = ANE+CPU, 0x7 = Auto), binds
/// ping-pong hidden buffers (`x` <-> `out`), broadcasts shared per-step inputs across every stage,
/// binds resident `state<>` inout buffers per stage, and encodes all stages onto one stream.
BasaltE5Pipeline *basalt_e5rt_pipeline_create(
    int32_t stage_count,
    const uint8_t *mil_bytes,
    const size_t *mil_offsets,
    const size_t *mil_lengths,
    const uint8_t *weight_bytes,
    const size_t *weight_offsets,
    const size_t *weight_lengths,
    uint64_t device_mask,
    char *error,
    size_t error_capacity);

/// Destroys the pipeline, releasing its e5rt stream, operations, buffers, and temporary cache directory.
void basalt_e5rt_pipeline_destroy(BasaltE5Pipeline *pipeline);

/// Writes dense bytes into a shared input buffer by name (`"x"`, `"qcos"`, `"qsin"`, `"kcos"`,
/// `"ksin"`, `"mask"`, `"slot_oh"`, `"slot_keep"`, etc.). Returns 0 on success.
int32_t basalt_e5rt_pipeline_write_input(
    BasaltE5Pipeline *pipeline, const char *name, const void *source, size_t byte_count);

/// Copies the final stage's `"out"` hidden buffer into `destination`. Returns 0 on success.
int32_t basalt_e5rt_pipeline_read_output(
    const BasaltE5Pipeline *pipeline, void *destination, size_t byte_count);

/// Zeros every resident `state<>` buffer across all stages (e.g. on `reset()`). Returns 0 on success.
int32_t basalt_e5rt_pipeline_zero_states(BasaltE5Pipeline *pipeline);

/// Writes dense bytes into a named resident `state<>` buffer (e.g. `"kc_0"`, `"vc_0"`).
int32_t basalt_e5rt_pipeline_write_state(
    BasaltE5Pipeline *pipeline, const char *name, const void *source, size_t byte_count);

/// Reads dense bytes from a named resident `state<>` buffer (diagnostics / verification).
int32_t basalt_e5rt_pipeline_read_state(
    const BasaltE5Pipeline *pipeline, const char *name, void *destination, size_t byte_count);

/// Executes every encoded stage in the chained stream with ONE host submission. Returns 0 on success.
int32_t basalt_e5rt_pipeline_execute(
    BasaltE5Pipeline *pipeline, char *error, size_t error_capacity);

/// Returns the number of resident `state<>` inout buffers bound across all stages.
int32_t basalt_e5rt_pipeline_state_count(const BasaltE5Pipeline *pipeline);

#endif  // CBASALT_ANE_H
