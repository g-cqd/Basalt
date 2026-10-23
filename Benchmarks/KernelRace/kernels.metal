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
// Fixed C256/S16 compiler controls for the authored blocked plans. Both routes receive
// exactly the same packed X[64,16,4] + W[256,256], output layout and 2-D grid.
// Each output's FMAs remain in increasing channel order; only the weight reuse differs.
template<uint Outputs>
inline void densePacked(device const float *packed, device float *y, uint offset, uint2 tid) {
    float sums[Outputs];
    for (uint p=0; p<Outputs; ++p) sums[p]=0.0f;
    for (uint block=0; block<64; ++block) {
        float4 weights=*(device const float4 *)(packed+offset+tid.y*256+block*4);
        for (uint p=0; p<Outputs; ++p) {
            float4 values=*(device const float4 *)(packed+(block*16+tid.x*Outputs+p)*4);
            sums[p]=fma(values.x,weights.x,sums[p]);
            sums[p]=fma(values.y,weights.y,sums[p]);
            sums[p]=fma(values.z,weights.z,sums[p]);
            sums[p]=fma(values.w,weights.w,sums[p]);
        }
    }
    for (uint p=0; p<Outputs; ++p) y[tid.y*16+tid.x*Outputs+p]=sums[p];
}
kernel void densePackedOne(device const float *packed [[buffer(0)]], device float *y [[buffer(1)]],
                           constant uint &offset [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
    densePacked<1>(packed,y,offset,tid); // exact 16x256 grid
}
kernel void densePackedTwo(device const float *packed [[buffer(0)]], device float *y [[buffer(1)]],
                           constant uint &offset [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
    densePacked<2>(packed,y,offset,tid); // exact 8x256 grid
}

kernel void dense16(device const half *x [[buffer(0)]],device half *y [[buffer(1)]],device const half *w [[buffer(2)]],constant uint &width [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    uint o=i/width,s=i%width;float sum=0;for(uint c=0;c<256;++c)sum=fma(float(w[o*256+c]),float(x[c*width+s]),sum);y[i]=half(sum);
}
