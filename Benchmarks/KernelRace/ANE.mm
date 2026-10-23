#include "Race.hpp"
#include <filesystem>
struct ANE final:Route {
    BasaltANEModel *model=nullptr;
    std::vector<_Float16> output;
    size_t rows,rowBytes,rowStride;
    bool lastTransfer=false;
    ANE(const std::string& key,size_t n,bool matrix):Route(key,true,n,matrix),output(n),
        rows(matrix?DataSet::channels:64),rowBytes(n/rows*2),rowStride((rowBytes+63)/64*64) {
        if((matrix&&key=="ane-jit-f16")||(!matrix&&key!="ane-jit-f16"))throw Unavailable("ANE route does not implement this workload");
        if(n%rows||n>1<<20)throw Unavailable("ANE shape is outside the bounded 1M-element family");
        if(basalt_ane_probe()!=0)throw Unavailable(basalt_ane_probe_detail());
        data.prepare(0);
        const char *exportPath=std::getenv("KERNEL_RACE_EXPORT");
        NSString *name=exportPath?@"race_export":[@"race_" stringByAppendingString:[NSUUID.UUID.UUIDString stringByReplacingOccurrencesOfString:@"-" withString:@"_"]];
        bool convolution=key=="ane-conv-f16";
        NSString *shape=matrix&&!convolution?[NSString stringWithFormat:@"[%zu, %zu]",rows,n/rows]:[NSString stringWithFormat:@"[1, %zu, 1, %zu]",rows,n/rows];
        NSMutableString *mil=[NSMutableString stringWithFormat:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n{\nfunc main<ios18>(tensor<fp16, %@> x) {\n",shape];
        std::vector<unsigned char> weights(4096,0);
        auto put32=[&](size_t offset,uint32_t value){std::memcpy(weights.data()+offset,&value,4);};
        auto put64=[&](size_t offset,uint64_t value){std::memcpy(weights.data()+offset,&value,8);};
        put32(0,1);put32(4,2);
        if(matrix) {
            size_t weightBytes=data.weights16.size()*2;weights.resize(4096+weightBytes);
            put32(64,0xdeadbeef);put32(68,1);put64(72,weightBytes);put64(80,4096);
            std::memcpy(weights.data()+4096,data.weights16.data(),weightBytes);
            NSString *weightShape=convolution?@"[256, 256, 1, 1]":@"[256, 256]";
            [mil appendFormat:@"tensor<fp16, %@> w = const()[name=string(\"w\"), val=tensor<fp16, %@>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n",weightShape,weightShape];
            if(convolution) {
                [mil appendString:@"string pad_type = const()[name=string(\"pad_type\"), val=string(\"valid\")];\ntensor<int32, [2]> strides = const()[name=string(\"strides\"), val=tensor<int32, [2]>([1,1])];\ntensor<int32, [4]> pad = const()[name=string(\"pad\"), val=tensor<int32, [4]>([0,0,0,0])];\nint32 groups = const()[name=string(\"groups\"), val=int32(1)];\n"];
                [mil appendFormat:@"tensor<fp16, %@> %@ = conv(dilations=strides,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=w,x=x)[name=string(\"%@\")];\n",shape,name,name];
            } else {
                [mil appendString:@"bool tx = const()[name=string(\"tx\"), val=bool(false)];\nbool ty = const()[name=string(\"ty\"), val=bool(false)];\n"];
                [mil appendFormat:@"tensor<fp16, %@> %@ = matmul(transpose_x=tx,transpose_y=ty,x=w,y=x)[name=string(\"%@\")];\n",shape,name,name];
            }
        } else {
            [mil appendFormat:@"fp16 scale = const()[name=string(\"scale\"), val=fp16(1.5)];\ntensor<fp16, %@> %@ = mul(x=x,y=scale)[name=string(\"%@\")];\n",shape,name,name];
        }
        [mil appendFormat:@"} -> (%@);\n}\n",name];
        NSData *text=[mil dataUsingEncoding:NSUTF8StringEncoding];
        if(exportPath) {
            std::filesystem::path path(exportPath);
            if(std::filesystem::exists(path))throw std::runtime_error("export directory must not exist");
            std::filesystem::create_directories(path/"weights");
            NSError *error=nil;
            if(![text writeToFile:@((path/"model.mil").c_str()) options:NSDataWritingWithoutOverwriting error:&error]||
                ![[NSData dataWithBytes:weights.data() length:weights.size()] writeToFile:@((path/"weights/weight.bin").c_str()) options:NSDataWritingWithoutOverwriting error:&error])
                throw std::runtime_error("MIL/weight export failed");
        }
        size_t bytes=rowStride*rows;char error[4096]={0};
        model=basalt_ane_model_create(static_cast<const char*>(text.bytes),text.length,weights.data(),weights.size(),&bytes,1,&bytes,1,error,sizeof(error));
        if(!model)throw std::runtime_error(std::string("ANE JIT create: ")+error);
    }
    ~ANE()override {if(model)basalt_ane_model_destroy(model);}
    void prepare(unsigned seed)override {
        data.prepare(seed);
        if(basalt_ane_model_write_input(model,0,data.halfInput.data(),rowBytes,rowStride,rows))throw std::runtime_error("ANE input copy");
    }
    double run(size_t repetitions,bool,bool transfer)override {
        lastTransfer=transfer;char error[4096]={0};
        for(size_t i=0;i<repetitions;++i) {
            if(transfer&&basalt_ane_model_write_input(model,0,data.halfInput.data(),rowBytes,rowStride,rows))throw std::runtime_error("ANE input copy");
            if(basalt_ane_model_evaluate(model,error,sizeof(error)))throw std::runtime_error(std::string("ANE evaluate: ")+error);
            if(transfer&&basalt_ane_model_read_output(model,0,output.data(),rowBytes,rowStride,rows))throw std::runtime_error("ANE output copy");
        }return -1;
    }
    void verify()override {
        if(!lastTransfer&&basalt_ane_model_read_output(model,0,output.data(),rowBytes,rowStride,rows))throw std::runtime_error("ANE read");
        data.verify(output.data(),true);
    }
    size_t nativeBytes()const override {return 0;}
};
std::unique_ptr<Route> aneRoute(const std::string& key,size_t n,bool matrix) {return std::make_unique<ANE>(key,n,matrix);}
