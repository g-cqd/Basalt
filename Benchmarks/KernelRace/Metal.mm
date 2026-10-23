#include "Race.hpp"
#import <Metal/Metal.h>
#include <sys/sysctl.h>
static std::string detail(NSError *error) {const char *text=error.description.UTF8String;return text?text:"no NSError";}
struct GPU final:Route {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> x,y;
    size_t threads;
    bool lastTransfer=false;
    std::vector<unsigned char> expectedX,copied;
    GPU(const std::string& key,NSString *directory):Route(key,key.find("f16")!=std::string::npos) {
        device=MTLCreateSystemDefaultDevice();if(!device)throw Unavailable("no Metal device");
        queue=[device newCommandQueue];if(!queue)throw std::runtime_error("Metal queue");
        bool direct=key.rfind("agx-",0)==0;
        NSError *error=nil;id<MTLLibrary> library;
        MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
        if(direct) {
            if([device supportsFamily:MTLGPUFamilyApple9]||![device supportsFamily:MTLGPUFamilyApple7])throw Unavailable("AGX2 only; AGX3 is not supported");
            NSString *target=[NSString stringWithContentsOfFile:[directory stringByAppendingPathComponent:@"agx-target"] encoding:NSUTF8StringEncoding error:&error];
            if(!target)throw Unavailable("no pinned envelope for this part/build");
            char brand[128]={0},build[128]={0};size_t length=sizeof(brand);
            if(sysctlbyname("machdep.cpu.brand_string",brand,&length,nullptr,0))throw Unavailable("CPU identity unavailable");
            length=sizeof(build);if(sysctlbyname("kern.osversion",build,&length,nullptr,0))throw Unavailable("OS build unavailable");
            std::string expected=std::string(brand)=="Apple M1"&&std::string(build)=="26B5101f"?"g13g-26B5101f":std::string(brand)=="Apple M2 Pro"&&std::string(build)=="26B5112a"?"g14s-26B5112a":"";
            NSString *trimmed=[target stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
            if(expected.empty()||expected!=trimmed.UTF8String)throw Unavailable("captured envelope is not verified for this exact part/build");
            library=[device newLibraryWithURL:[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:@"interface.metallib"]] error:&error];
            if(!library)throw std::runtime_error(std::string("interface library: ")+detail(error));
            descriptor.computeFunction=[library newFunctionWithName:@"axpy"];
            MTLBinaryArchiveDescriptor *archiveDescriptor=[MTLBinaryArchiveDescriptor new];
            archiveDescriptor.url=[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:half?@"scale-f16.metalar":@"scale-f32.metalar"]];
            id<MTLBinaryArchive> archive=[device newBinaryArchiveWithDescriptor:archiveDescriptor error:&error];
            if(!archive)throw std::runtime_error(std::string("archive: ")+detail(error));
            descriptor.binaryArchives=@[archive];
        } else {
            library=[device newLibraryWithURL:[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:@"compiled.metallib"]] error:&error];
            if(!library)throw std::runtime_error(std::string("compiled library: ")+detail(error));
            NSString *function=key=="metal-f32"?@"scale32":key=="metal-f32x4"?@"scale32x4":key=="metal-f16"?@"scale16":@"scale16x2";
            descriptor.computeFunction=[library newFunctionWithName:function];
        }
        if(!descriptor.computeFunction)throw std::runtime_error("Metal function missing");
        pipeline=[device newComputePipelineStateWithDescriptor:descriptor options:direct?MTLPipelineOptionFailOnBinaryArchiveMiss:MTLPipelineOptionNone reflection:nil error:&error];
        if(!pipeline)throw std::runtime_error(std::string("pipeline: ")+detail(error));
        size_t allocation=data.bytes(half)+2*guardBytes;
        x=[device newBufferWithLength:allocation options:MTLResourceStorageModeShared];
        y=[device newBufferWithLength:allocation options:MTLResourceStorageModeShared];
        if(!x||!y)throw std::runtime_error("Metal buffer allocation");
        threads=elements;
        if(key=="metal-f32x4")threads/=4;
        if(key=="metal-f16x2"||key=="agx-f16x2")threads/=2;
        expectedX.resize(allocation);copied.resize(data.bytes(half));
    }
    void prepare(unsigned seed)override {
        data.prepare(seed);size_t bytes=data.bytes(half);
        std::memset(x.contents,0xa5,guardBytes);std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,data.input(half),bytes);
        std::memset(static_cast<unsigned char*>(x.contents)+guardBytes+bytes,0x3c,guardBytes);
        std::memcpy(expectedX.data(),x.contents,x.length);
        std::memset(y.contents,0x5a,guardBytes);std::memset(static_cast<unsigned char*>(y.contents)+guardBytes,0xff,bytes);
        std::memset(static_cast<unsigned char*>(y.contents)+guardBytes+bytes,0xc3,guardBytes);
    }
    double submit(size_t count) {
        id<MTLCommandBuffer> command=[queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
        if(!command||!encoder)throw std::runtime_error("Metal encoder allocation");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:x offset:guardBytes atIndex:0];[encoder setBuffer:y offset:guardBytes atIndex:1];
        if(name.rfind("agx-",0)==0){float a=1.5f;[encoder setBytes:&a length:sizeof(a) atIndex:2];}
        const size_t width=std::min<size_t>(pipeline.maxTotalThreadsPerThreadgroup,pipeline.threadExecutionWidth);
        if(!width)throw std::runtime_error("Metal threadgroup limit");
        for(size_t i=0;i<count;++i) {
            [encoder dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            if(i+1<count)[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [encoder endEncoding];[command commit];[command waitUntilCompleted];
        if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error(std::string("GPU completion: ")+detail(command.error));
        return command.GPUEndTime>command.GPUStartTime?command.GPUEndTime-command.GPUStartTime:-1;
    }
    double run(size_t count,bool batch,bool transfer)override {
        lastTransfer=transfer;
        if(batch)return submit(count);
        double deviceSeconds=0;
        for(size_t i=0;i<count;++i) {
            if(transfer)std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,data.input(half),data.bytes(half));
            double time=submit(1);if(time<0)deviceSeconds=-1;else if(deviceSeconds>=0)deviceSeconds+=time;
            if(transfer)std::memcpy(copied.data(),static_cast<unsigned char*>(y.contents)+guardBytes,data.bytes(half));
        }return deviceSeconds;
    }
    void verify()override {
        if(std::memcmp(expectedX.data(),x.contents,x.length))throw std::runtime_error("GPU changed input or x guards");
        const auto *bytes=static_cast<const unsigned char*>(y.contents);
        for(size_t i=0;i<guardBytes;++i)if(bytes[i]!=0x5a||bytes[y.length-guardBytes+i]!=0xc3)throw std::runtime_error("GPU y guard corruption");
        data.verify(bytes+guardBytes,half);if(lastTransfer)data.verify(copied.data(),half);
    }
    size_t nativeBytes()const override {return x.length+y.length;}
    bool supportsBatch()const override{return true;}
};
std::unique_ptr<Route> metalRoute(const std::string& key,NSString *directory){return std::make_unique<GPU>(key,directory);}
