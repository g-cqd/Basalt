#include <metal_stdlib>
using namespace metal;
// Exact grids: 4096 scalar, 1024 float4, 2048 half2 threads; every binding has 4096 elements.
kernel void scale32(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*1.5f;}
kernel void scale32x4(device const float4 *x [[buffer(0)]],device float4 *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*1.5f;}
kernel void scale16(device const half *x [[buffer(0)]],device half *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*half(1.5);}
kernel void scale16x2(device const half2 *x [[buffer(0)]],device half2 *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*half(1.5);}
