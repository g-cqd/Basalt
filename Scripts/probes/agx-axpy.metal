#include <metal_stdlib>
using namespace metal;

// The final fadd32 is the controlled machine-code edit site; the preceding fma keeps a live input.
kernel void axpy(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                 constant float &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = fma(a, x[i], y[i]) + 1.5f;
}
