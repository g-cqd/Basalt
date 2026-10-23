#include "Race.hpp"
#include <iostream>
#include <sstream>
#include <pthread.h>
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
            const std::array<std::string,10> known={"cpu-f16","cpu-f32","vdsp-f32","metal-f32","metal-f32x4","metal-f16","metal-f16x2","agx-f32","agx-f16x2","ane-jit-f16"};
            if(std::find(known.begin(),known.end(),key)==known.end())throw std::runtime_error("unknown route");
            uint64_t start=ticks();std::unique_ptr<Route> route;
            if(key=="cpu-f16"||key=="cpu-f32"||key=="vdsp-f32")route=cpuRoute(key);
            else if(key=="ane-jit-f16")route=aneRoute();
            else if(key.rfind("agx-",0)==0||key.rfind("metal-",0)==0)route=metalRoute(key,@(argv[3]));
            else throw std::runtime_error("unknown route");
            route->prepare(0);
            emit(@{@"oracle_expected_fnv64":@(route->data.oracleHash()),@"status":@"ready",@"route":@(key.c_str()),@"setup_ns":@(ticks()-start),
                @"wire_dtype":route->half?@"fp16":@"fp32",@"native_buffer_bytes":route->nativeBytes()?@(route->nativeBytes()):[NSNull null],
                @"batch_supported":@(route->supportsBatch()),@"thermal_state":@(NSProcessInfo.processInfo.thermalState)});
            std::string line;
            while(std::getline(std::cin,line)) {
                @autoreleasepool {
                    if(line.size()>128)throw std::runtime_error("command too long");
                    std::istringstream words(line);std::string mode,extra;size_t count;unsigned seed;
                    if(!(words>>mode>>count>>seed)||words>>extra||count==0||count>65536)throw std::runtime_error("bad sample command");
                    bool batch=mode=="batch",transfer=mode=="transfer";
                    if(mode!="resident"&&!batch&&!transfer&&mode!="corrupt")throw std::runtime_error("bad mode");
                    if(batch&&!route->supportsBatch()){emit(@{@"status":@"unsupported",@"reason":@"no batched submission API in this route"});continue;}
                    route->prepare(seed);BasaltMeter *meter=argc==5?basalt_meter_start():nullptr;
                    start=ticks();double gpu=route->run(count,batch,transfer);uint64_t elapsed=ticks()-start;
                    BasaltMeterSample energy={};if(meter)energy=basalt_meter_stop(meter);
                    NSDictionary *rawEnergy=energy.available?@{@"seconds":@(energy.seconds),@"cpu_j":@(energy.cpu_joules),@"gpu_j":@(energy.gpu_joules),@"ane_j":@(energy.ane_joules),@"dram_j":@(energy.dram_joules),@"ane_bandwidth_events":@(energy.ane_bandwidth_events)}:nil;
                    if(mode=="corrupt")route->corrupt();
                    route->verify();
                    emit(@{@"raw_energy":rawEnergy?:[NSNull null],@"net_energy_status":@"not_established: no stable idle subtraction; short counter windows are diagnostic only",@"status":@"ok",@"host_ns":@(elapsed),@"gpu_ns":gpu>=0?@(gpu*1e9):[NSNull null],
                        @"verified_outputs":@(elements),@"iterations":@(count),@"thermal_state":@(NSProcessInfo.processInfo.thermalState)});
                }
            }
            return 0;
        }catch(const Unavailable& e){emit(@{@"status":@"unavailable",@"reason":@(e.what())});return 3;}
        catch(const std::exception& e){emit(@{@"status":@"error",@"reason":@(e.what())});return 1;}
    }
}
