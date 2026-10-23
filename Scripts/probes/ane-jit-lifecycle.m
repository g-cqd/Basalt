// Observe our own in-memory JIT model's paths/options before compile, after compile and after load.
// clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation ane-jit-lifecycle.m -o /tmp/ane-jit-lifecycle
// No direct cache edits, privilege changes, or inspection of other models. The unique source bundle is removed.
#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static void show(id object, NSString *property) {
    // Only the known object-returning selectors listed below are passed here, never integer getters.
    SEL selector = NSSelectorFromString(property);
    if ([object respondsToSelector:selector]) NSLog(@"%@: %@", property, MSG(id, id, SEL)(object, selector));
}

int main(void) {
    @autoreleasepool {
        if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) return 1;
        Class descriptor = objc_getClass("_ANEInMemoryModelDescriptor"), modelClass = objc_getClass("_ANEInMemoryModel");
        if (![descriptor respondsToSelector:@selector(modelWithMILText:weights:optionsPlist:)] ||
            ![modelClass respondsToSelector:@selector(inMemoryModelWithDescriptor:)]) return 1;
        NSString *name = [@"basalt_jit_" stringByAppendingString:
            [NSUUID.UUID.UUIDString stringByReplacingOccurrencesOfString:@"-" withString:@"_"]];
        NSString *mil = [NSString stringWithFormat:
            @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n{\n"
            " func main<ios18>(tensor<fp16, [1, 64, 1, 64]> x) {\n"
            " tensor<fp16, [1, 64, 1, 64]> %@ = add(x=x,y=x)[name=string(\"%@\")];\n"
            " } -> (%@);\n}\n", name, name, name];
        NSData *data = [mil dataUsingEncoding:NSUTF8StringEncoding];
        uint32_t header[1024] = {1, 2};
        NSData *blob = [NSData dataWithBytes:header length:sizeof(header)];
        id d = MSG(id, Class, SEL, id, id, id)(descriptor, @selector(modelWithMILText:weights:optionsPlist:),
            data, @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": blob}}, nil);
        id model = MSG(id, Class, SEL, id)(modelClass, @selector(inMemoryModelWithDescriptor:), d);
        if (![model respondsToSelector:@selector(compileWithQoS:options:error:)] ||
            ![model respondsToSelector:@selector(loadWithQoS:options:error:)] ||
            ![model respondsToSelector:@selector(unloadWithQoS:error:)]) return 1;
        NSString *identifier = MSG(id, id, SEL)(model, @selector(hexStringIdentifier));
        NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
        NSFileManager *files = NSFileManager.defaultManager;
        if ([files fileExistsAtPath:path]) return 2;
        NSError *error = nil;
        if (![files createDirectoryAtPath:[path stringByAppendingPathComponent:@"weights"]
             withIntermediateDirectories:YES attributes:nil error:&error]) return 1;
        BOOL written = [data writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES] &&
            [blob writeToFile:[path stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        NSLog(@"os=%@ source=%@", NSProcessInfo.processInfo.operatingSystemVersionString, path);
        for (NSString *property in @[@"modelURL", @"localModelPath", @"compilerOptionsFileName", @"model"]) show(model, property);
        if ([model respondsToSelector:@selector(compilerOptionsWithOptions:isCompiledModelCached:)]) {
            NSLog(@"compile options: %@", MSG(id, id, SEL, id, BOOL)(model,
                @selector(compilerOptionsWithOptions:isCompiledModelCached:), @{}, NO));
        }
        BOOL compiled = written && MSG(BOOL, id, SEL, unsigned, id, NSError **)(model,
            @selector(compileWithQoS:options:error:), 21, @{}, &error);
        NSLog(@"compile=%d error=%@", compiled, error);
        show(model, @"modelURL");
        show(model, @"model");
        NSLog(@"own files=%@", [files subpathsAtPath:path]);
        BOOL loaded = NO;
        if (compiled) {
            error = nil;
            loaded = MSG(BOOL, id, SEL, unsigned, id, NSError **)(model,
                @selector(loadWithQoS:options:error:), 21, @{}, &error);
            NSLog(@"load=%d error=%@", loaded, error);
            show(model, @"model");
        }
        Class strings = objc_getClass("_ANEStrings");
        for (NSString *property in @[@"modelBinaryName", @"userTempDirectory", @"cloneDirectory",
                                    @"userCloneDirectory", @"buildSpecificUserModelDataVaultDirectory"]) show(strings, property);
        BOOL unloaded = NO;
        if (loaded) {
            error = nil;
            unloaded = MSG(BOOL, id, SEL, unsigned, NSError **)(model, @selector(unloadWithQoS:error:), 21, &error);
            NSLog(@"unload=%d error=%@", unloaded, error);
        }
        [files removeItemAtPath:path error:nil];
        return loaded && unloaded ? 0 : 1;
    }
}
