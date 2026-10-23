#include "Race.hpp"
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#include <atomic>
struct CPU final:Route {
    std::vector<_Float16> x16,y16;
    std::vector<float> x32,y32;
    bool accelerate;
    explicit CPU(const std::string& key,size_t elements,bool matrix):Route(key,key=="cpu-f16",elements,matrix),x16(half?elements:0),y16(half?elements:0),x32(half?0:elements),y32(half?0:elements),accelerate(key=="vdsp-f32"||key=="blas-f32"),copied(data.bytes(half)) {
        if((matrix&&key=="vdsp-f32")||(!matrix&&key=="blas-f32"))throw Unavailable("route does not implement this workload");
    }
    void prepare(unsigned seed)override {
        data.prepare(seed);if(half)x16=data.halfInput;else x32=data.floatInput;
        std::fill(y16.begin(),y16.end(),std::bit_cast<_Float16>(uint16_t(0x7e01)));
        std::fill(y32.begin(),y32.end(),std::bit_cast<float>(uint32_t(0x7fc00001)));
    }
    __attribute__((noinline)) void execute() {
        if(data.dense) {
            const size_t c=DataSet::channels,s=data.elements/c;
            if(accelerate)cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,static_cast<int>(c),static_cast<int>(s),static_cast<int>(c),1,data.weights32.data(),static_cast<int>(c),x32.data(),static_cast<int>(s),0,y32.data(),static_cast<int>(s));
            else if(half){std::fill(y16.begin(),y16.end(),static_cast<_Float16>(0));for(size_t o=0;o<c;++o)for(size_t k=0;k<c;++k)for(size_t t=0;t<s;++t)y16[o*s+t]+=data.weights16[o*c+k]*x16[k*s+t];}
            else {std::fill(y32.begin(),y32.end(),0);for(size_t o=0;o<c;++o)for(size_t k=0;k<c;++k)for(size_t t=0;t<s;++t)y32[o*s+t]+=data.weights32[o*c+k]*x32[k*s+t];}
        }
        else if(half) {for(size_t i=0;i<data.elements;++i)y16[i]=static_cast<_Float16>(x16[i]*static_cast<_Float16>(1.5));}
        else if(accelerate) {float scale=1.5f;vDSP_vsmul(x32.data(),1,&scale,y32.data(),1,data.elements);}
        else {for(size_t i=0;i<data.elements;++i)y32[i]=x32[i]*1.5f;}
        // Compiler-only barrier keeps repeated observable calls; it emits no CPU memory fence.
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    double run(size_t repetitions,bool,bool transfer)override {
        lastTransfer=transfer;
        for(size_t r=0;r<repetitions;++r) {
            if(transfer) {
                if(half)std::memcpy(x16.data(),data.halfInput.data(),data.bytes(true));
                else std::memcpy(x32.data(),data.floatInput.data(),data.bytes(false));
            }
            execute();
            if(transfer) {
                if(half)std::memcpy(copied.data(),y16.data(),data.bytes(true));
                else std::memcpy(copied.data(),y32.data(),data.bytes(false));
            }
        }return -1;
    }
    std::vector<unsigned char> copied;
    bool lastTransfer=false;
    void verify()override {
        const void *output=half?static_cast<const void*>(y16.data()):y32.data();
        data.verify(output,half);if(lastTransfer)data.verify(copied.data(),half);
        if(std::memcmp(half?static_cast<const void*>(x16.data()):x32.data(),data.input(half),data.bytes(half)))throw std::runtime_error("CPU input changed");
    }
    size_t nativeBytes()const override {return (x16.size()+y16.size())*2+(x32.size()+y32.size())*4;}
    void corrupt()override {if(half)y16[0]=0;else y32[0]=0;}
};
std::unique_ptr<Route> cpuRoute(const std::string& key,size_t n,bool matrix) {return std::make_unique<CPU>(key,n,matrix);}
