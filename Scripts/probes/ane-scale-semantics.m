// Capture the ordinary JIT path's scalar-multiply outputs. No precompiled loading or system changes.
// Build/run via Native/tools/capture-ane-scale.sh. Standalone C at the existing CBasaltANE boundary;
// offline Rust tests, not this probe's host casts, decide which numerical model matches the hardware.
#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include "CBasaltANE.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t halfBits(_Float16 value) {
    uint16_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static _Float16 fromBits(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static BOOL writeBytes(NSString *path, const void *bytes, size_t length) {
    NSError *error = nil;
    BOOL ok = [[NSData dataWithBytes:bytes length:length]
        writeToFile:path options:NSDataWritingWithoutOverwriting error:&error];
    if (!ok) fprintf(stderr, "write %s: %s\n", path.UTF8String, error.description.UTF8String);
    return ok;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "usage: ane-scale-semantics SCALAR NEW_OUTPUT_PREFIX\n");
            return 2;
        }
        char *end = NULL;
        errno = 0;
        float scalar = strtof(argv[1], &end);
        if (errno || end == argv[1] || *end || !isfinite(scalar) || fabsf(scalar) > 65504) {
            fprintf(stderr, "expected a finite scalar within binary16 range\n");
            return 2;
        }
        NSString *prefix = @(argv[2]);
        NSString *inputPath = [prefix stringByAppendingString:@".input.bin"];
        NSString *outputPath = [prefix stringByAppendingString:@".output.bin"];
        if ([NSFileManager.defaultManager fileExistsAtPath:inputPath] ||
            [NSFileManager.defaultManager fileExistsAtPath:outputPath]) return 2;
        // Unique output names avoid colliding with another process's content-addressed source bundle.
        NSString *name = [@"basalt_scale_" stringByAppendingString:
            [NSUUID.UUID.UUIDString stringByReplacingOccurrencesOfString:@"-" withString:@"_"]];
        NSString *mil = [NSString stringWithFormat:
            @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n{\n"
            " func main<ios18>(tensor<fp16, [1, 64, 1, 64]> x) {\n"
            " fp16 scale = const()[name=string(\"scale\"), val=fp16(%s)];\n"
            " tensor<fp16, [1, 64, 1, 64]> %@ = mul(x=x,y=scale)[name=string(\"%@\")];\n"
            " } -> (%@);\n}\n", argv[1], name, name, name];
        NSData *text = [mil dataUsingEncoding:NSUTF8StringEncoding];
        uint32_t weights[1024] = {1, 2};
        size_t bytes = 8192;
        char error[4096] = {0};
        BasaltANEModel *model = basalt_ane_model_create(
            text.bytes, text.length, weights, sizeof(weights), &bytes, 1, &bytes, 1, error, sizeof(error));
        if (!model) { fprintf(stderr, "create: %s\n", error); return 1; }
        uint16_t input[4096], output[4096];
        // Positive normal halfwords 0x3000..0x37ff, then their negative counterparts.
        // Both arrays own 8192 bytes and remain alive through the synchronous copy/evaluate/read calls.
        for (int i = 0; i < 4096; i++) input[i] = (uint16_t)(0x3000 + i % 2048 + (i >= 2048 ? 0x8000 : 0));
        int status = basalt_ane_model_write_input(model, 0, input, 128, 128, 64);
        if (!status) status = basalt_ane_model_evaluate(model, error, sizeof(error));
        if (!status) status = basalt_ane_model_read_output(model, 0, output, 128, 128, 64);
        int bad16 = 0, bad32 = 0, discriminating = 0;
        if (!status) {
            for (int i = 0; i < 4096; i++) {
                float x = (float)fromBits(input[i]);
                uint16_t roundedConstant = halfBits((_Float16)(x * (float)(_Float16)scalar));
                uint16_t unroundedConstant = halfBits((_Float16)(x * scalar));
                if (roundedConstant != unroundedConstant) discriminating++;
                if (output[i] != roundedConstant) bad16++;
                if (output[i] != unroundedConstant) bad32++;
            }
            if (!writeBytes(inputPath, input, sizeof(input)) || !writeBytes(outputPath, output, sizeof(output))) status = 1;
        }
        Class device = objc_getClass("_ANEDeviceInfo");
        id part = nil;
        if ([device respondsToSelector:@selector(aneSubTypeAndVariant)]) {
            part = ((id(*)(Class, SEL))objc_msgSend)(device, @selector(aneSubTypeAndVariant));
        }
        printf("os=%s device=%s scalar=%s scalar16=%04x status=%d rne16_mismatches=%d "
               "rne32_mismatches=%d discriminating=%d error=%s\n",
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, [part UTF8String] ?: "unknown",
               argv[1], halfBits((_Float16)scalar), status, bad16, bad32, discriminating, error);
        basalt_ane_model_destroy(model);
        // Zero means capture succeeded, NOT that either provisional host-cast oracle matched.
        return status ? 1 : 0;
    }
}
