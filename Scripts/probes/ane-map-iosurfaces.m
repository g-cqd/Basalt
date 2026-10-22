// Build and run:
//   clang -O2 -fobjc-arc -framework Foundation -framework IOSurface -o /tmp/ane-map ane-map-iosurfaces.m && /tmp/ane-map
// Probe for roadmap 0001 and the ADR-0002 ledger; results are in docs/diary/2026-10-22-01.md. It needs the
// neural engine and free disk space (the compiler writes a bundle under the temporary directory).
//
// Exercises _ANEInMemoryModel mapIOSurfacesWithRequest:cacheInference:error: on a real compiled model,
// and races a request that was mapped against one that was not, alternated in one loop.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <dlfcn.h>
#include <mach/mach_time.h>

static id (*send_o)(id, SEL, ...) = (void *)objc_msgSend;
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static IOSurfaceRef surface(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth : @(bytes), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bytes), (id)kIOSurfaceAllocSize : @(bytes), (id)kIOSurfacePixelFormat : @0});
}
static double nowms(void) {
    static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}
static id makeRequest(Class req, Class obj, IOSurfaceRef in, IOSurfaceRef out) {
    id wi = MSG(id, Class, SEL, IOSurfaceRef)(obj, @selector(objectWithIOSurface:), in);
    id wo = MSG(id, Class, SEL, IOSurfaceRef)(obj, @selector(objectWithIOSurface:), out);
    return MSG(id, Class, SEL, id, id, id, id, id, id, id)(req,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[wi], @[@0], @[wo], @[@0], nil, nil, @0);
}
int main(void) {
    @autoreleasepool {
        if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) { puts("no framework"); return 1; }
        Class desc = objc_getClass("_ANEInMemoryModelDescriptor"), model = objc_getClass("_ANEInMemoryModel");
        Class req = objc_getClass("_ANERequest"), obj = objc_getClass("_ANEIOSurfaceObject");
        NSString *mil = @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n{\n"
            "  func main<ios18>(tensor<fp16, [1, 64, 1, 32]> x) {\n"
            "    tensor<fp16, [1, 64, 1, 32]> y = identity(x=x)[name=string(\"y\")];\n  } -> (y);\n}\n";
        NSMutableData *blob = [NSMutableData dataWithLength:4096];
        uint32_t *w = blob.mutableBytes; w[0] = 1; w[1] = 2;
        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *weights = @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : blob}};
        id d = MSG(id, Class, SEL, id, id, id)(desc, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
        id m = MSG(id, Class, SEL, id)(model, @selector(inMemoryModelWithDescriptor:), d);
        NSString *ident = MSG(id, id, SEL)(m, @selector(hexStringIdentifier));
        NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:ident];
        [[NSFileManager defaultManager] createDirectoryAtPath:[path stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [blob writeToFile:[path stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        NSError *e = nil;
        BOOL ok = MSG(BOOL, id, SEL, unsigned, id, NSError **)(m, @selector(compileWithQoS:options:error:), 21, @{}, &e);
        printf("compile: %d %s\n", ok, e.localizedDescription.UTF8String ?: "");
        ok = ok && MSG(BOOL, id, SEL, unsigned, id, NSError **)(m, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
        if (!ok) { printf("load failed: %s\n", e.localizedDescription.UTF8String ?: ""); return 1; }
        size_t bytes = 64 * 64; // 64 rows, each padded to 64 bytes (32 fp16 = 64 bytes)
        IOSurfaceRef inA = surface(bytes), outA = surface(bytes), inB = surface(bytes), outB = surface(bytes);
        IOSurfaceLock(inA, 0, NULL); memset(IOSurfaceGetBaseAddress(inA), 0x3c, bytes); IOSurfaceUnlock(inA, 0, NULL);
        IOSurfaceLock(inB, 0, NULL); memset(IOSurfaceGetBaseAddress(inB), 0x3c, bytes); IOSurfaceUnlock(inB, 0, NULL);
        id reqA = makeRequest(req, obj, inA, outA), reqB = makeRequest(req, obj, inB, outB);

        SEL evalSel = @selector(evaluateWithQoS:options:request:error:);
        e = nil;
        BOOL pre = MSG(BOOL, id, SEL, unsigned, id, id, NSError **)(m, evalSel, 21, @{}, reqA, &e);
        printf("evaluate before mapping: %d %s\n", pre, e.localizedDescription.UTF8String ?: "");

        e = nil;
        SEL mapSel = @selector(mapIOSurfacesWithRequest:cacheInference:error:);
        printf("responds to map: %d\n", [m respondsToSelector:mapSel]);
        BOOL mapped = MSG(BOOL, id, SEL, id, BOOL, NSError **)(m, mapSel, reqA, YES, &e);
        printf("map (request A, cacheInference YES): %d  error: %s\n", mapped, e.localizedDescription.UTF8String ?: "none");

        e = nil;
        BOOL post = MSG(BOOL, id, SEL, unsigned, id, id, NSError **)(m, evalSel, 21, @{}, reqA, &e);
        printf("evaluate after mapping:  %d %s\n", post, e.localizedDescription.UTF8String ?: "");
        IOSurfaceLock(outA, kIOSurfaceLockReadOnly, NULL);
        printf("output[0..3] after mapped evaluate: %02x %02x %02x %02x (input was 3c)\n",
               ((uint8_t *)IOSurfaceGetBaseAddress(outA))[0], ((uint8_t *)IOSurfaceGetBaseAddress(outA))[1],
               ((uint8_t *)IOSurfaceGetBaseAddress(outA))[2], ((uint8_t *)IOSurfaceGetBaseAddress(outA))[3]);
        IOSurfaceUnlock(outA, kIOSurfaceLockReadOnly, NULL);

        // Alternate mapped (A) and unmapped (B), so load and thermal drift hit both arms equally.
        enum { N = 400, ROUNDS = 5 };
        double bestA = 1e9, bestB = 1e9;
        for (int r = 0; r < ROUNDS; r++) {
            double a = 0, b = 0;
            for (int i = 0; i < N; i++) {
                // Order flips every iteration, so neither arm is always the one that follows the other.
                for (int k = 0; k < 2; k++) {
                    BOOL mappedFirst = (i & 1) == 0;
                    id which = ((k == 0) == mappedFirst) ? reqA : reqB;
                    double t = nowms();
                    MSG(BOOL, id, SEL, unsigned, id, id, NSError **)(m, evalSel, 21, @{}, which, &e);
                    double dt = nowms() - t;
                    if (which == reqA) a += dt; else b += dt;
                }
            }
            if (a / N < bestA) bestA = a / N;
            if (b / N < bestB) bestB = b / N;
        }
        printf("per-evaluate, best of %d rounds of %d, alternated: mapped %.1f us, unmapped %.1f us, ratio %.3f\n",
               ROUNDS, N, bestA * 1000, bestB * 1000, bestB / bestA);
        MSG(void, id, SEL, id)(m, @selector(unmapIOSurfacesWithRequest:), reqA);
        e = nil; MSG(BOOL, id, SEL, unsigned, NSError **)(m, @selector(unloadWithQoS:error:), 21, &e);
    }
    return 0;
}
