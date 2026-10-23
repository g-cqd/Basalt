#include "Race.hpp"
#import <Accelerate/Accelerate.h>
#include <atomic>
struct CPU final:Route {
    std::vector<_Float16> x16,y16;
    std::vector<float> x32,y32;
    bool accelerate;
    explicit CPU(const std::string& key):Route(key,key=="cpu-f16"),x16(half?elements:0),y16(half?elements:0),x32(half?0:elements),y32(half?0:elements),accelerate(key=="vdsp-f32"),copied(data.bytes(half)) {}
    void prepare(unsigned seed)override {
        data.prepare(seed);if(half)x16=data.halfInput;else x32=data.floatInput;
        std::fill(y16.begin(),y16.end(),std::bit_cast<_Float16>(uint16_t(0x7e01)));
        std::fill(y32.begin(),y32.end(),std::bit_cast<float>(uint32_t(0x7fc00001)));
    }
    __attribute__((noinline)) void execute() {
        if(half) {for(size_t i=0;i<elements;++i)y16[i]=static_cast<_Float16>(x16[i]*static_cast<_Float16>(1.5));}
        else if(accelerate) {float scale=1.5f;vDSP_vsmul(x32.data(),1,&scale,y32.data(),1,elements);}
        else {for(size_t i=0;i<elements;++i)y32[i]=x32[i]*1.5f;}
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
std::unique_ptr<Route> cpuRoute(const std::string& key) {return std::make_unique<CPU>(key);}
