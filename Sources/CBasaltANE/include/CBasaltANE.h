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

void basalt_ane_model_destroy(BasaltANEModel *model);

#endif  // CBASALT_ANE_H
