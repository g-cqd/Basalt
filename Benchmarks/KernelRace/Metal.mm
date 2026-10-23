#include "Race.hpp"
#import <Metal/Metal.h>
#include <sys/sysctl.h>
static std::string detail(NSError *error) {const char *text=error.description.UTF8String;return text?text:"no NSError";}
struct GPU final:Route {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> x,y,w;
    size_t threads;
    bool lastTransfer=false;
    bool packedDense=false;
    bool blockedDense=false,looped=false,tiled2=false;
    std::vector<float> blockedInput;
    size_t inputBytes=0;
    std::vector<unsigned char> expectedX,expectedW,copied;
    GPU(const std::string& key,NSString *directory,size_t elements,bool matrix):Route(key,key.find("f16")!=std::string::npos,elements,matrix) {
        device=MTLCreateSystemDefaultDevice();if(!device)throw Unavailable("no Metal device");
        queue=[device newCommandQueue];if(!queue)throw std::runtime_error("Metal queue");
        bool direct=key.rfind("agx-",0)==0;
        tiled2=key=="agx-dense-tiled2-f32"||key=="metal-dense-tiled2-f32";
        blockedDense=key=="agx-dense4-f32"||key=="agx-dense4-loop-f32"||key=="metal-dense4-f32"||tiled2;
        looped=key.find("loop")!=std::string::npos||tiled2;
        packedDense=key=="agx-dense-f32"||key=="agx-dense-loop-f32"||blockedDense;
        if(blockedDense)blockedInput.resize(elements);
        if(packedDense&&(!matrix||elements!=4096))throw Unavailable("authored dense plan is fixed at C256/S16");
        if(matrix&&!packedDense&&(direct||(key!="metal-f32"&&key!="metal-f16")))throw Unavailable("this route has no dense kernel; no scale substitution");
        if(direct&&key.find("map")==std::string::npos&&key.find("wide")==std::string::npos&&key.find("native")==std::string::npos&&elements>(half?131072:65536))throw Unavailable("legacy AGX launch bound; choose a checked map profile");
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
            archiveDescriptor.url=[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:packedDense?(tiled2?@"dense256s16-tiled2.metalar":(blockedDense?(looped?@"dense256s16-four-loop.metalar":@"dense256s16-four.metalar"):(looped?@"dense256s16-loop.metalar":@"dense256s16.metalar"))):[NSString stringWithFormat:@"scale-%@%@.metalar",key.find("native")!=std::string::npos?@"native-":key.find("wide")!=std::string::npos?@"wide-":key.find("map")!=std::string::npos?@"map-":@"",half?@"f16":@"f32"]]];
            id<MTLBinaryArchive> archive=[device newBinaryArchiveWithDescriptor:archiveDescriptor error:&error];
            if(!archive)throw std::runtime_error(std::string("archive: ")+detail(error));
            descriptor.binaryArchives=@[archive];
        } else {
            library=[device newLibraryWithURL:[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:@"compiled.metallib"]] error:&error];
            if(!library)throw std::runtime_error(std::string("compiled library: ")+detail(error));
            NSString *function=key=="metal-f32"?@"scale32":key=="metal-f32x4"?@"scale32x4":key=="metal-f16"?@"scale16":key=="metal-f16x8"?@"scale16x8":@"scale16x2";
            if(packedDense)function=tiled2?@"densePackedTwo":@"densePackedOne";
            else if(matrix)function=half?@"dense16":@"dense32";
            descriptor.computeFunction=[library newFunctionWithName:function];
        }
        if(!descriptor.computeFunction)throw std::runtime_error("Metal function missing");
        pipeline=[device newComputePipelineStateWithDescriptor:descriptor options:direct?MTLPipelineOptionFailOnBinaryArchiveMiss:MTLPipelineOptionNone reflection:nil error:&error];
        if(!pipeline)throw std::runtime_error(std::string("pipeline: ")+detail(error));
        size_t allocation=data.bytes(half)+2*guardBytes;
        inputBytes=data.bytes(half)+(packedDense?DataSet::channels*DataSet::channels*4:0);
        x=[device newBufferWithLength:inputBytes+2*guardBytes options:MTLResourceStorageModeShared];
        y=[device newBufferWithLength:allocation options:MTLResourceStorageModeShared];
        if(!x||!y)throw std::runtime_error("Metal buffer allocation");
        threads=elements;
        if(key=="metal-f32x4")threads/=4;
        if(half&&(key=="metal-f16x2"||direct))threads/=2;
        if(key.find("wide")!=std::string::npos||key.find("native")!=std::string::npos)threads/=4;
        if(key=="metal-f16x8")threads/=8;
        expectedX.resize(x.length);copied.resize(data.bytes(half));
        if(matrix&&!packedDense){size_t size=DataSet::channels*DataSet::channels*(half?2:4)+2*guardBytes;w=[device newBufferWithLength:size options:MTLResourceStorageModeShared];if(!w)throw std::runtime_error("weight buffer allocation");expectedW.resize(size);}
    }
    void prepare(unsigned seed)override {
        data.prepare(seed);size_t bytes=data.bytes(half);
        if(data.dense&&!packedDense){std::memset(w.contents,0x96,w.length);std::memcpy(static_cast<unsigned char*>(w.contents)+guardBytes,half?static_cast<const void*>(data.weights16.data()):data.weights32.data(),w.length-2*guardBytes);std::memcpy(expectedW.data(),w.contents,w.length);}
        std::memset(x.contents,0xa5,guardBytes);std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,data.input(half),bytes);
        if(packedDense)std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes+bytes,data.weights32.data(),data.weights32.size()*4);
        std::memset(static_cast<unsigned char*>(x.contents)+guardBytes+inputBytes,0x3c,guardBytes);
        if(blockedDense){for(size_t c=0;c<256;++c)for(size_t s=0;s<16;++s)blockedInput[(c/4*16+s)*4+c%4]=data.floatInput[c*16+s];std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,blockedInput.data(),data.bytes(false));}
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
        if(packedDense){uint32_t offset=4096;[encoder setBytes:&offset length:4 atIndex:2];}
        else if(data.dense){unsigned width=static_cast<unsigned>(data.elements/DataSet::channels);[encoder setBuffer:w offset:guardBytes atIndex:2];[encoder setBytes:&width length:4 atIndex:3];}
        else if(name.rfind("agx-",0)==0){float a=1.5f;[encoder setBytes:&a length:sizeof(a) atIndex:2];}
        const size_t width=std::min<size_t>(pipeline.maxTotalThreadsPerThreadgroup,pipeline.threadExecutionWidth);
        if(!width)throw std::runtime_error("Metal threadgroup limit");
        size_t denseWidth=tiled2?8:16;
        size_t denseRows=width/denseWidth; // one full SIMD group for either tile width
        if(packedDense&&!denseRows)throw Unavailable("pipeline cannot hold one dense grid row");
        for(size_t i=0;i<count;++i) {
            if(packedDense)[encoder dispatchThreads:MTLSizeMake(denseWidth,256,1) threadsPerThreadgroup:MTLSizeMake(denseWidth,denseRows,1)];
            else [encoder dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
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
            if(transfer)std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,blockedDense?static_cast<const void*>(blockedInput.data()):data.input(half),data.bytes(half));
            double time=submit(1);if(time<0)deviceSeconds=-1;else if(deviceSeconds>=0)deviceSeconds+=time;
            if(transfer)std::memcpy(copied.data(),static_cast<unsigned char*>(y.contents)+guardBytes,data.bytes(half));
        }return deviceSeconds;
    }
    void verify()override {
        if(data.dense&&!packedDense&&std::memcmp(expectedW.data(),w.contents,w.length))throw std::runtime_error("GPU changed weights/guards");
        if(std::memcmp(expectedX.data(),x.contents,x.length))throw std::runtime_error("GPU changed input or x guards");
        const auto *bytes=static_cast<const unsigned char*>(y.contents);
        for(size_t i=0;i<guardBytes;++i)if(bytes[i]!=0x5a||bytes[y.length-guardBytes+i]!=0xc3)throw std::runtime_error("GPU y guard corruption");
        data.verify(bytes+guardBytes,half);if(lastTransfer)data.verify(copied.data(),half);
    }
    const char *nativeLayout()const override {
        if(blockedDense)return "packed X[C/4,S,4] then W[O,C]; packing outside timed block";
        if(packedDense)return "packed X[C,S] then W[O,C]; packing outside timed block";
        return Route::nativeLayout();
    }
    size_t nativeBytes()const override {return x.length+y.length+w.length;}
    bool supportsBatch()const override{return true;}
};
std::unique_ptr<Route> metalRoute(const std::string& key,NSString *directory,size_t n,bool matrix){return std::make_unique<GPU>(key,directory,n,matrix);}
