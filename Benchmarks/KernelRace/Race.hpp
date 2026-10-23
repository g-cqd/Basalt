#pragma once
#import <Foundation/Foundation.h>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" {
#include "CBasaltANE.h"
#include "CBasaltMeter.h"
}
constexpr size_t defaultElements=4096, guardBytes=256;
struct Unavailable:std::runtime_error {using std::runtime_error::runtime_error;};
struct DataSet {
    size_t elements;
    bool dense;
    static constexpr size_t channels=256;
    std::vector<_Float16> weights16;
    std::vector<float> weights32;
    std::vector<_Float16> halfInput,halfExpected;
    std::vector<float> floatInput,floatExpected;
    explicit DataSet(size_t n,bool matrix):elements(n),dense(matrix),weights16(matrix?channels*channels:0),weights32(matrix?channels*channels:0),halfInput(elements),halfExpected(elements),floatInput(elements),floatExpected(elements) {}
    void prepare(unsigned seed);
    static unsigned weight(size_t i) {return 1+((static_cast<uint32_t>(i)*2654435761u)>>31);}
    static unsigned inputValue(size_t i,unsigned seed) {return 1+((static_cast<uint32_t>(i)*2246822519u+seed*3266489917u)>>31);}
    const void *input(bool half)const {return half?static_cast<const void*>(halfInput.data()):floatInput.data();}
    size_t bytes(bool half)const {return elements*(half?2:4);}
    void verify(const void *output,bool half)const;
    uint64_t oracleHash()const {
        uint64_t hash=0xcbf29ce484222325ULL;
        for(auto value:halfExpected) {auto word=std::bit_cast<uint16_t>(value);for(auto byte:{unsigned(word&255),unsigned(word>>8)}) {hash^=byte;hash*=0x100000001b3ULL;}}
        return hash;
    }
};
struct Route {
    DataSet data;
    std::string name;
    bool half;
    explicit Route(std::string key,bool fp16,size_t n,bool matrix):data(n,matrix),name(std::move(key)),half(fp16){}
    virtual ~Route()=default;
    virtual void prepare(unsigned seed)=0;
    // batch means one submission, not parallel requests; unsupported routes explicitly refuse it.
    virtual double run(size_t repetitions,bool batch,bool transfer)=0;
    virtual void verify()=0;
    virtual size_t nativeBytes()const=0;
    virtual bool supportsBatch()const {return false;}
    virtual const char *nativeLayout()const {return data.dense?"X[C,S], W[O,C], Y[O,S]":"linear elements";}
    virtual void corrupt() {throw std::runtime_error("fault injection is CPU-only");}
};
std::unique_ptr<Route> cpuRoute(const std::string&,size_t,bool);
std::unique_ptr<Route> metalRoute(const std::string&,NSString*,size_t,bool);
std::unique_ptr<Route> aneRoute(const std::string&,size_t,bool);
std::unique_ptr<Route> mpsRoute(size_t,bool);
inline uint64_t ticks() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
