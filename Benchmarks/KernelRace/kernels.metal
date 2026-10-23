#include <metal_stdlib>
using namespace metal;
// Exact grids: 4096 scalar, 1024 float4, 2048 half2 threads; every binding has 4096 elements.
kernel void scale32(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*1.5f;}
kernel void scale32x4(device const float4 *x [[buffer(0)]],device float4 *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*1.5f;}
kernel void scale16(device const half *x [[buffer(0)]],device half *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*half(1.5);}
struct Half8 {half4 low;half4 high;};
kernel void scale16x8(device const Half8 *x [[buffer(0)]],device Half8 *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {Half8 z=x[i];z.low*=half(1.5);z.high*=half(1.5);y[i]=z;}
kernel void scale16x2(device const half2 *x [[buffer(0)]],device half2 *y [[buffer(1)]],uint i [[thread_position_in_grid]]) {y[i]=x[i]*half(1.5);}

kernel void dense32(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],device const float *w [[buffer(2)]],constant uint &width [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    uint o=i/width,s=i%width;float sum=0;for(uint c=0;c<256;++c)sum=fma(w[o*256+c],x[c*width+s],sum);y[i]=sum;
}
kernel void dense16(device const half *x [[buffer(0)]],device half *y [[buffer(1)]],device const half *w [[buffer(2)]],constant uint &width [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    uint o=i/width,s=i%width;float sum=0;for(uint c=0;c<256;++c)sum=fma(float(w[o*256+c]),float(x[c*width+s]),sum);y[i]=half(sum);
}
