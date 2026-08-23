// The whole private-API surface of this engine, in one header.
//
// Everything below drives four Objective-C classes that ship inside
// AppleNeuralEngine.framework and are not declared in any SDK:
// `_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`, `_ANERequest` and
// `_ANEIOSurfaceObject`. They are reached by `dlopen` plus `objc_getClass`, and
// called through `objc_msgSend` casts because there are no headers to import.
//
// This is a C target rather than Swift for three reasons, in order of how much
// they cost to learn:
//
//   1. Swift cannot express an `objc_msgSend` call to a class it has no
//      declaration for. Every workaround (an @objc protocol, a dynamic
//      `perform`) either loses the argument types or cannot pass a struct.
//   2. The classes hold each other by reference and the request holds the
//      surfaces, so their lifetimes have to be managed as one unit. ARC does
//      that correctly for an Objective-C object and does not do it for object
//      pointers in a malloc'd C struct.
//   3. Keeping it here means the unsafe surface is auditable by counting the
//      functions in this file. There are nine.
//
// Nothing here escapes a raw pointer to Swift. Data crosses by copy, through
// `write_input` and `read_output`, so IOSurface locking never has to be
// expressed as a lifetime the caller is responsible for keeping.
//
// Verified on macOS 27.0 build 26A5388g, unentitled, uid 501, SIP enabled. The
// `aned` daemon holds the IOKit entitlement and brokers the work; this process
// never touches IOKit.

#ifndef CBASALT_ANE_H
#define CBASALT_ANE_H

#include <stddef.h>
#include <stdint.h>

/// An opaque compiled and loaded model, with its input and output surfaces.
typedef struct BasaltANEModel BasaltANEModel;

/// Whether this machine can run a compiled region at all.
///
/// Returns 0 when the framework loads and every class this bridge needs
/// resolves. A non-zero result is a reason, not a failure: a machine without
/// the framework is a machine this backend reports itself unavailable on.
///
///   0  available
///   1  AppleNeuralEngine.framework could not be loaded
///   2  the framework loaded but a required class is missing
///   3  no neural engine device is present in the registry
int32_t basalt_ane_probe(void);

/// The `dlerror` text from the last failed probe, or an empty string.
const char *basalt_ane_probe_detail(void);

/// Compiles and loads a MIL program, and allocates its I/O surfaces.
///
/// The MIL text and the weights blob are also written to a directory named by
/// the model's own `hexStringIdentifier`, because the compiler rejects an
/// in-memory descriptor whose bundle does not exist on disk
/// (`verifyBundleAtPath: invalid model`) — despite the class being called
/// `_ANEInMemoryModelDescriptor`. The directory is removed by
/// `basalt_ane_model_destroy`.
///
/// `input_bytes` and `output_bytes` are *surface* sizes, which include the
/// hardware's row padding and are larger than the dense tensors whenever the
/// innermost extent is not a multiple of 32 fp16 elements.
///
/// Input surfaces are zeroed once here, so the per-token writes below never
/// have to touch the padding between rows — and so the padding can never hold
/// stale bytes that a reduction over the innermost axis would fold in.
///
/// @param error       filled with a phase-prefixed reason on failure.
/// @return NULL on failure.
BasaltANEModel *basalt_ane_model_create(
    const char *mil_text, size_t mil_length,
    const void *weights, size_t weights_length,
    const size_t *input_bytes, int32_t input_count,
    const size_t *output_bytes, int32_t output_count,
    char *error, size_t error_capacity);

/// Copies a densely-packed tensor into input surface `index`, one row at a
/// time.
///
/// @param row_bytes   bytes of real data per row.
/// @param row_stride  bytes between rows in the surface; >= `row_bytes`.
/// @param row_count   number of rows.
/// @return 0 on success.
int32_t basalt_ane_model_write_input(
    BasaltANEModel *model, int32_t index, const void *source,
    size_t row_bytes, size_t row_stride, size_t row_count);

/// Copies output surface `index` back into a densely-packed tensor.
///
/// Same geometry as `basalt_ane_model_write_input`. Reading a padded surface
/// densely is the mistake that returns plausible, wrong numbers.
/// @return 0 on success.
int32_t basalt_ane_model_read_output(
    BasaltANEModel *model, int32_t index, void *destination,
    size_t row_bytes, size_t row_stride, size_t row_count);

/// Runs one inference. Returns 0 on success.
///
/// Not thread-safe: one model, one caller at a time. The Swift wrapper holds a
/// mutex over this call.
int32_t basalt_ane_model_evaluate(BasaltANEModel *model, char *error, size_t error_capacity);

/// Unloads the model, releases the surfaces, and removes the bundle directory.
void basalt_ane_model_destroy(BasaltANEModel *model);

#endif  // CBASALT_ANE_H
