// Try the explicit precompiled route on the unmodified add.mil corpus program (64 x 64 fp16).
// clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework IOSurface \
//     ane-run-hwx.m -o /tmp/ane-run-hwx
// /tmp/ane-run-hwx CAPTURED_ADD.hwx
// macOS 27.2 (26B5112a) reads the descriptors but refuses load, code 57 / underlying 23 / stage 4.
// This does not establish whether the ordinary JIT path accepts an edited program.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <dlfcn.h>

#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static NSString *exportedString(void *framework, const char *name) {
    NSString *__unsafe_unretained *value = (NSString *__unsafe_unretained *)dlsym(framework, name);
    return value ? *value : nil;
}

static IOSurfaceRef makeSurface(void) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @8192, (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @8192,
        (id)kIOSurfaceAllocSize: @8192, (id)kIOSurfacePixelFormat: @0});
}

static int evaluate(id client, id model) {
    IOSurfaceRef input = makeSurface(), output = makeSurface();
    int result = 1;
    if (!input || !output || IOSurfaceGetAllocSize(input) < 8192 || IOSurfaceGetAllocSize(output) < 8192) goto cleanup;
    if (IOSurfaceLock(input, 0, NULL) != kIOReturnSuccess) goto cleanup;
    _Float16 *x = IOSurfaceGetBaseAddress(input);
    if (x) for (int i = 0; i < 4096; i++) x[i] = (_Float16)(((i % 17) - 8) / 4.0f);
    IOSurfaceUnlock(input, 0, NULL);
    if (!x) goto cleanup;
    if (IOSurfaceLock(output, 0, NULL) != kIOReturnSuccess) goto cleanup;
    _Float16 *sentinel = IOSurfaceGetBaseAddress(output);
    if (sentinel) for (int i = 0; i < 4096; i++) sentinel[i] = -123;
    IOSurfaceUnlock(output, 0, NULL);
    if (!sentinel) goto cleanup;
    {
        Class wrapper = objc_getClass("_ANEIOSurfaceObject"), request = objc_getClass("_ANERequest");
        if (![wrapper respondsToSelector:@selector(objectWithIOSurface:)] ||
            ![request respondsToSelector:@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:)]) goto cleanup;
        id wi = MSG(id, Class, SEL, IOSurfaceRef)(wrapper, @selector(objectWithIOSurface:), input);
        id wo = MSG(id, Class, SEL, IOSurfaceRef)(wrapper, @selector(objectWithIOSurface:), output);
        if (!wi || !wo) goto cleanup;
        id r = MSG(id, Class, SEL, id, id, id, id, id, id, id)(request,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wi], @[@0], @[wo], @[@0], nil, nil, @0);
        if (!r || ![client respondsToSelector:@selector(evaluateWithModel:options:request:qos:error:)]) goto cleanup;
        NSError *error = nil;
        BOOL ok = MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client,
            @selector(evaluateWithModel:options:request:qos:error:), model, @{}, r, 21, &error);
        printf("evaluate=%d error=%s\n", ok, error.description.UTF8String ?: "none");
        if (!ok || IOSurfaceLock(output, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) goto cleanup;
        const _Float16 *y = IOSurfaceGetBaseAddress(output);
        int mismatches = 0;
        if (y) for (int i = 0; i < 4096; i++) if ((float)y[i] != 2 * ((i % 17) - 8) / 4.0f) mismatches++;
        printf("elements=4096 mismatches=%d readable=%d\n", mismatches, y != NULL);
        IOSurfaceUnlock(output, kIOSurfaceLockReadOnly, NULL);
        result = y && mismatches == 0 ? 0 : 1;
    }
cleanup:
    if (input) CFRelease(input);
    if (output) CFRelease(output);
    return result;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 2 || ![NSFileManager.defaultManager isReadableFileAtPath:@(argv[1])]) {
            fprintf(stderr, "usage: ane-run-hwx CAPTURED_ADD.hwx\n");
            return 2;
        }
        void *framework = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!framework) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        Class modelClass = objc_getClass("_ANEModel"), clientClass = objc_getClass("_ANEClient");
        Class device = objc_getClass("_ANEDeviceInfo");
        NSString *key = exportedString(framework, "kANEFModelTypeKey");
        NSString *value = exportedString(framework, "kANEFModelPreCompiledValue");
        if (![modelClass respondsToSelector:@selector(modelAtURL:key:)] ||
            ![clientClass respondsToSelector:@selector(sharedConnection)] || !key || !value) {
            puts("private API absent"); return 1;
        }
        if ([device respondsToSelector:@selector(aneSubTypeAndVariant)]) {
            printf("device=%s\n", [MSG(id, Class, SEL)(device, @selector(aneSubTypeAndVariant)) UTF8String]);
        }
        id model = MSG(id, Class, SEL, id, id)(modelClass, @selector(modelAtURL:key:),
            [NSURL fileURLWithPath:@(argv[1])], nil);
        id client = MSG(id, Class, SEL)(clientClass, @selector(sharedConnection));
        if (!model || ![client respondsToSelector:@selector(loadModel:options:qos:error:)] ||
            ![client respondsToSelector:@selector(unloadModel:options:qos:error:)]) return 1;
        NSError *error = nil;
        BOOL loaded = MSG(BOOL, id, SEL, id, id, unsigned, NSError **)(client,
            @selector(loadModel:options:qos:error:), model, @{key: value}, 21, &error);
        printf("os=%s load=%d error=%s\n", NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String,
               loaded, error.description.UTF8String ?: "none");
        if (!loaded) return 1;
        int result = evaluate(client, model);
        error = nil;
        BOOL unloaded = MSG(BOOL, id, SEL, id, id, unsigned, NSError **)(client,
            @selector(unloadModel:options:qos:error:), model, @{}, 21, &error);
        printf("unload=%d error=%s\n", unloaded, error.description.UTF8String ?: "none");
        return unloaded ? result : 1;
    }
}
