#include <metal_stdlib>
using namespace metal;
kernel void axpy(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],constant float &a [[buffer(2)]],uint i [[thread_position_in_grid]]){
float v0=x[i+0u];
float v1=x[i+65536u];
float z=y[i];
z=fma(a,v0,z);
z=fma(a,v1,z);
y[i]=z;
}
