#include "Race.hpp"
void DataSet::prepare(unsigned seed) {
    if(dense) {
        for(size_t i=0;i<weights16.size();++i){weights16[i]=static_cast<_Float16>(weight(i));weights32[i]=static_cast<float>(weight(i));}
        for(size_t i=0;i<elements;++i){halfInput[i]=static_cast<_Float16>(inputValue(i,seed));floatInput[i]=static_cast<float>(inputValue(i,seed));}
        const size_t width=elements/channels;
        for(size_t o=0;o<channels;++o)for(size_t s=0;s<width;++s){
            unsigned sum=0;for(size_t c=0;c<channels;++c)sum+=weight(o*channels+c)*inputValue(c*width+s,seed);
            if(sum>1024)throw std::runtime_error("dense oracle exceeds exact-half domain");
            halfExpected[o*width+s]=static_cast<_Float16>(sum);floatExpected[o*width+s]=static_cast<float>(sum);
        }
        return;
    }
    for(size_t i=0;i<elements;++i) {
        const uint16_t sign=((i/256+seed)%2)?0x8000:0;
        const uint16_t mantissa=static_cast<uint16_t>(1024+4*(i%256));
        const uint16_t input=static_cast<uint16_t>(sign|0x3000|(mantissa-1024));
        // Exact integer oracle for 1.5 times a normal half with a four-aligned significand.
        const unsigned product=3*mantissa, shift=product<4096?1:2;
        if(product% (1u<<shift))throw std::runtime_error("oracle domain is not exact");
        const uint16_t expected=static_cast<uint16_t>(sign|((12+shift-1)<<10)|((product>>shift)-1024));
        halfInput[i]=std::bit_cast<_Float16>(input);
        halfExpected[i]=std::bit_cast<_Float16>(expected);
        floatInput[i]=static_cast<float>(halfInput[i]);floatExpected[i]=static_cast<float>(halfExpected[i]);
    }
}
void DataSet::verify(const void *output,bool half)const {
    const auto *bytes=static_cast<const unsigned char*>(output);
    for(size_t i=0;i<elements;++i) {
        if(half) {
            uint16_t actual;std::memcpy(&actual,bytes+2*i,2);
            if(actual!=std::bit_cast<uint16_t>(halfExpected[i]))throw std::runtime_error("FP16 oracle mismatch at "+std::to_string(i));
        } else {
            uint32_t actual;std::memcpy(&actual,bytes+4*i,4);
            if(actual!=std::bit_cast<uint32_t>(floatExpected[i]))throw std::runtime_error("FP32 oracle mismatch at "+std::to_string(i));
        }
    }
}
