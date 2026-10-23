#include <metal_stdlib>
using namespace metal;
kernel void axpy(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],constant float &a [[buffer(2)]],uint i [[thread_position_in_grid]]){
float v0=x[i+0u];
float v1=x[i+65536u];
float v2=x[i+131072u];
float v3=x[i+196608u];
float v4=x[i+262144u];
float v5=x[i+327680u];
float v6=x[i+393216u];
float v7=x[i+458752u];
float v8=x[i+524288u];
float v9=x[i+589824u];
float v10=x[i+655360u];
float v11=x[i+720896u];
float v12=x[i+786432u];
float v13=x[i+851968u];
float v14=x[i+917504u];
float v15=x[i+983040u];
float z=y[i];
z=fma(a,v0,z);
z=fma(a,v1,z);
z=fma(a,v2,z);
z=fma(a,v3,z);
z=fma(a,v4,z);
z=fma(a,v5,z);
z=fma(a,v6,z);
z=fma(a,v7,z);
z=fma(a,v8,z);
z=fma(a,v9,z);
z=fma(a,v10,z);
z=fma(a,v11,z);
z=fma(a,v12,z);
z=fma(a,v13,z);
z=fma(a,v14,z);
z=fma(a,v15,z);
y[i]=z;
}
