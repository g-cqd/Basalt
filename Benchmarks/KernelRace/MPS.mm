#include "Race.hpp"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
struct MPS final:Route {
    id<MTLDevice> device;id<MTLCommandQueue> queue;id<MTLBuffer> x,y,w;
    MPSMatrix *xm,*ym,*wm;MPSMatrixMultiplication *operation;
    std::vector<unsigned char> expectedX,expectedW,copied;
    bool lastTransfer=false;
    MPS(size_t n,bool matrix):Route("mps-f32",false,n,matrix) {
        if(!matrix)throw Unavailable("MPS matrix route requires dense workload");
        device=MTLCreateSystemDefaultDevice();if(!device)throw Unavailable("no Metal device");queue=[device newCommandQueue];
        const size_t c=DataSet::channels,width=n/c,bytes=data.bytes(false),weightBytes=c*c*4;
        x=[device newBufferWithLength:bytes+2*guardBytes options:MTLResourceStorageModeShared];
        y=[device newBufferWithLength:bytes+2*guardBytes options:MTLResourceStorageModeShared];
        w=[device newBufferWithLength:weightBytes+2*guardBytes options:MTLResourceStorageModeShared];
        if(!queue||!x||!y||!w)throw std::runtime_error("MPS allocation");
        MPSMatrixDescriptor *input=[MPSMatrixDescriptor matrixDescriptorWithRows:c columns:width rowBytes:width*4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *weights=[MPSMatrixDescriptor matrixDescriptorWithRows:c columns:c rowBytes:c*4 dataType:MPSDataTypeFloat32];
        xm=[[MPSMatrix alloc] initWithBuffer:x offset:guardBytes descriptor:input];
        ym=[[MPSMatrix alloc] initWithBuffer:y offset:guardBytes descriptor:input];
        wm=[[MPSMatrix alloc] initWithBuffer:w offset:guardBytes descriptor:weights];
        operation=[[MPSMatrixMultiplication alloc] initWithDevice:device transposeLeft:false transposeRight:false resultRows:c resultColumns:width interiorColumns:c alpha:1 beta:0];
        expectedX.resize(x.length);expectedW.resize(w.length);copied.resize(bytes);
    }
    void prepare(unsigned seed)override {
        data.prepare(seed);
        std::memset(x.contents,0xa5,x.length);std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,data.floatInput.data(),data.bytes(false));std::memcpy(expectedX.data(),x.contents,x.length);
        std::memset(w.contents,0x96,w.length);std::memcpy(static_cast<unsigned char*>(w.contents)+guardBytes,data.weights32.data(),data.weights32.size()*4);std::memcpy(expectedW.data(),w.contents,w.length);
        std::memset(y.contents,0x5a,y.length);std::memset(static_cast<unsigned char*>(y.contents)+guardBytes,0xff,data.bytes(false));
    }
    double submit(size_t count) {
        id<MTLCommandBuffer> command=[queue commandBuffer];if(!command)throw std::runtime_error("MPS command buffer");
        for(size_t i=0;i<count;++i)[operation encodeToCommandBuffer:command leftMatrix:wm rightMatrix:xm resultMatrix:ym];
        [command commit];[command waitUntilCompleted];
        if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("MPS command failed");
        return command.GPUEndTime>command.GPUStartTime?command.GPUEndTime-command.GPUStartTime:-1;
    }
    double run(size_t count,bool batch,bool transfer)override {
        lastTransfer=transfer;if(batch)return submit(count);double seconds=0;
        for(size_t i=0;i<count;++i){if(transfer)std::memcpy(static_cast<unsigned char*>(x.contents)+guardBytes,data.floatInput.data(),data.bytes(false));double t=submit(1);if(t<0)seconds=-1;else if(seconds>=0)seconds+=t;if(transfer)std::memcpy(copied.data(),static_cast<unsigned char*>(y.contents)+guardBytes,data.bytes(false));}
        return seconds;
    }
    void verify()override {
        if(std::memcmp(expectedX.data(),x.contents,x.length)||std::memcmp(expectedW.data(),w.contents,w.length))throw std::runtime_error("MPS input/weight corruption");
        const auto *bytes=static_cast<const unsigned char*>(y.contents);
        for(size_t i=0;i<guardBytes;++i)if(bytes[i]!=0x5a||bytes[y.length-guardBytes+i]!=0x5a)throw std::runtime_error("MPS output guards");
        data.verify(bytes+guardBytes,false);if(lastTransfer)data.verify(copied.data(),false);
    }
    size_t nativeBytes()const override{return x.length+y.length+w.length;}
    bool supportsBatch()const override{return true;}
};
std::unique_ptr<Route> mpsRoute(size_t n,bool matrix){return std::make_unique<MPS>(n,matrix);}
