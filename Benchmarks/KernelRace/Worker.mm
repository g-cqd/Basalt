#include "Race.hpp"
#include <iostream>
#include <sstream>
#include <pthread.h>
#include <charconv>
#include <thread>
static void emit(NSDictionary *record) {
    NSError *error=nil;NSData *json=[NSJSONSerialization dataWithJSONObject:record options:NSJSONWritingSortedKeys error:&error];
    if(!json)throw std::runtime_error("JSON serialization");
    std::cout.write(static_cast<const char*>(json.bytes),json.length);std::cout<<"\n"<<std::flush;
}
int main(int argc,const char **argv) {
    @autoreleasepool {
        try {
            if((argc!=4&&argc!=5)||std::string(argv[1])!="--worker"||(argc==5&&std::string(argv[4])!="--meter"))throw std::runtime_error("usage: kernel-race --worker ROUTE ASSETS");
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
            const std::string key=argv[2];
            const std::array<std::string,28> known={"cpu-f16","cpu-f32","vdsp-f32","metal-f32","metal-f32x4","metal-f16","metal-f16x2","metal-f16x8","agx-f32","agx-f16x2","agx-map-f32","agx-map-f16x2","agx-wide-f32x4","agx-wide-f16x8","ane-jit-f16","ane-conv-f16","ane-matmul-f16","blas-f32","mps-f32","agx-native-f32x4","agx-native-f16x8","agx-dense-f32","agx-dense4-f32","agx-dense-loop-f32","agx-dense4-loop-f32","agx-dense-tiled2-f32","metal-dense4-f32","metal-dense-tiled2-f32"};
            size_t elements=defaultElements;
            if(const char *text=std::getenv("KERNEL_RACE_ELEMENTS")) {auto end=text+std::strlen(text);auto parsed=std::from_chars(text,end,elements);if(parsed.ec!=std::errc{}||parsed.ptr!=end)throw std::runtime_error("invalid element count");}
            if(elements<8||elements>(1u<<24)||elements%8)throw std::runtime_error("element count must be eight-aligned in 8...16777216");
            if(std::find(known.begin(),known.end(),key)==known.end())throw std::runtime_error("unknown route");
            std::string workload=std::getenv("KERNEL_RACE_WORKLOAD")?std::getenv("KERNEL_RACE_WORKLOAD"):"scale";
            if(workload!="scale"&&workload!="dense")throw std::runtime_error("unknown workload");
            bool matrix=workload=="dense";if(matrix&&(elements<4096||elements%4096||elements>(1u<<20)))throw std::runtime_error("dense shape requires 4096-aligned elements through 1M");
            uint64_t start=ticks();std::unique_ptr<Route> route;
            if(key=="cpu-f16"||key=="cpu-f32"||key=="vdsp-f32"||key=="blas-f32")route=cpuRoute(key,elements,matrix);
            else if(key.rfind("ane-",0)==0)route=aneRoute(key,elements,matrix);
            else if(key=="mps-f32")route=mpsRoute(elements,matrix);
            else if(key.rfind("agx-",0)==0||key.rfind("metal-",0)==0)route=metalRoute(key,@(argv[3]),elements,matrix);
            else throw std::runtime_error("unknown route");
            route->prepare(0);
            emit(@{@"oracle_expected_fnv64":@(route->data.oracleHash()),@"status":@"ready",@"route":@(key.c_str()),@"setup_ns":@(ticks()-start),
                @"workload":@(workload.c_str()),@"native_layout":@(route->nativeLayout()),@"elements":@(elements),@"wire_dtype":route->half?@"fp16":@"fp32",@"native_buffer_bytes":route->nativeBytes()?@(route->nativeBytes()):[NSNull null],
                @"batch_supported":@(route->supportsBatch()),@"thermal_state":@(NSProcessInfo.processInfo.thermalState)});
            std::string line;
            while(std::getline(std::cin,line)) {
                @autoreleasepool {
                    if(line.size()>128)throw std::runtime_error("command too long");
                    std::istringstream words(line);std::string mode,extra;size_t count;unsigned seed;
                    if(!(words>>mode>>count>>seed)||words>>extra||count==0||count>65536)throw std::runtime_error("bad sample command");
                    if(mode=="idle") {
                        if(argc!=5||count>5000)throw std::runtime_error("idle requires metering and at most5000ms");
                        BasaltMeter *meter=basalt_meter_start();if(!meter){emit(@{@"status":@"idle",@"raw_energy":[NSNull null]});continue;}
                        std::this_thread::sleep_for(std::chrono::milliseconds(count));BasaltMeterSample e=basalt_meter_stop(meter);
                        emit(@{@"status":@"idle",@"raw_energy":e.available?@{@"seconds":@(e.seconds),@"cpu_j":@(e.cpu_joules),@"gpu_j":@(e.gpu_joules),@"ane_j":@(e.ane_joules),@"dram_j":@(e.dram_joules)}:[NSNull null]});continue;
                    }
                    bool energyMode=mode=="energy";if(energyMode&&(argc!=5||count>5000))throw std::runtime_error("energy requires metering and at most5000ms");
                    bool batch=energyMode?route->supportsBatch():mode=="batch",transfer=mode=="transfer";
                    if(mode!="resident"&&!batch&&!transfer&&mode!="corrupt"&&!energyMode)throw std::runtime_error("bad mode");
                    if(batch&&!route->supportsBatch()){emit(@{@"status":@"unsupported",@"reason":@"no batched submission API in this route"});continue;}
                    route->prepare(seed);BasaltMeter *meter=argc==5?basalt_meter_start():nullptr;
                    start=ticks();double gpu=0;size_t iterations=count;
                    if(energyMode){iterations=0;do{double part=route->run(32,batch,false);if(part<0)gpu=-1;else if(gpu>=0)gpu+=part;iterations+=32;}while(ticks()-start<count*1000000ULL);}
                    else gpu=route->run(count,batch,transfer);
                    uint64_t elapsed=ticks()-start;
                    BasaltMeterSample energy={};if(meter)energy=basalt_meter_stop(meter);
                    NSDictionary *rawEnergy=energy.available?@{@"seconds":@(energy.seconds),@"cpu_j":@(energy.cpu_joules),@"gpu_j":@(energy.gpu_joules),@"ane_j":@(energy.ane_joules),@"dram_j":@(energy.dram_joules),@"ane_bandwidth_events":@(energy.ane_bandwidth_events)}:nil;
                    if(mode=="corrupt")route->corrupt();
                    route->verify();
                    emit(@{@"raw_energy":rawEnergy?:[NSNull null],@"net_energy_status":@"not_established: no stable idle subtraction; short counter windows are diagnostic only",@"status":@"ok",@"host_ns":@(elapsed),@"gpu_ns":gpu>=0?@(gpu*1e9):[NSNull null],
                        @"verified_outputs":@(elements),@"iterations":@(iterations),@"thermal_state":@(NSProcessInfo.processInfo.thermalState)});
                }
            }
            return 0;
        }catch(const Unavailable& e){emit(@{@"status":@"unavailable",@"reason":@(e.what())});return 3;}
        catch(const std::exception& e){emit(@{@"status":@"error",@"reason":@(e.what())});return 1;}
    }
}
