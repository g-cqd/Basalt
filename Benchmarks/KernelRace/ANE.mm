#include "Race.hpp"
struct ANE final:Route {
    BasaltANEModel *model=nullptr;
    std::array<_Float16,elements> output;
    bool lastTransfer=false;
    ANE():Route("ane-jit-f16",true) {
        if(basalt_ane_probe()!=0)throw Unavailable(basalt_ane_probe_detail());
        NSString *name=[@"race_" stringByAppendingString:[NSUUID.UUID.UUIDString stringByReplacingOccurrencesOfString:@"-" withString:@"_"]];
        NSString *mil=[NSString stringWithFormat:
            @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n{\n"
            "func main<ios18>(tensor<fp16, [1, 64, 1, 64]> x) {\n"
            "fp16 scale = const()[name=string(\"scale\"), val=fp16(1.5)];\n"
            "tensor<fp16, [1, 64, 1, 64]> %@ = mul(x=x,y=scale)[name=string(\"%@\")];\n"
            "} -> (%@);\n}\n",name,name,name];
        NSData *text=[mil dataUsingEncoding:NSUTF8StringEncoding];uint32_t weights[1024]={1,2};
        size_t bytes=elements*2;char error[4096]={0};
        model=basalt_ane_model_create(static_cast<const char*>(text.bytes),text.length,weights,sizeof(weights),&bytes,1,&bytes,1,error,sizeof(error));
        if(!model)throw std::runtime_error(std::string("ANE JIT create: ")+error);
    }
    ~ANE()override {if(model)basalt_ane_model_destroy(model);}
    void prepare(unsigned seed)override {
        data.prepare(seed);
        if(basalt_ane_model_write_input(model,0,data.halfInput.data(),128,128,64))throw std::runtime_error("ANE input copy");
    }
    double run(size_t repetitions,bool,bool transfer)override {
        lastTransfer=transfer;
        char error[4096]={0};
        for(size_t i=0;i<repetitions;++i) {
            if(transfer&&basalt_ane_model_write_input(model,0,data.halfInput.data(),128,128,64))throw std::runtime_error("ANE input copy");
            if(basalt_ane_model_evaluate(model,error,sizeof(error)))throw std::runtime_error(std::string("ANE evaluate: ")+error);
            if(transfer&&basalt_ane_model_read_output(model,0,output.data(),128,128,64))throw std::runtime_error("ANE output copy");
        }return -1;
    }
    void verify()override {
        if(!lastTransfer&&basalt_ane_model_read_output(model,0,output.data(),128,128,64))throw std::runtime_error("ANE read");
        data.verify(output.data(),true);
    }
    size_t nativeBytes()const override {return 0;} // Opaque model/IOSurface allocation is not measured.
};
std::unique_ptr<Route> aneRoute() {return std::make_unique<ANE>();}
