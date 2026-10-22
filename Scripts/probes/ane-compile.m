// Capture a compiled ANE program without asking aned to compile it.
// clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation ane-compile.m -o /tmp/ane-compile
// /tmp/ane-compile INPUT.mil OUTPUT.hwx TARGET
// Private ABI observed on macOS 27.2 (26B5112a); this is a standalone research probe, not a backend.
#import <Foundation/Foundation.h>
#include <dlfcn.h>

typedef int (*CompileFunction)(CFDictionaryRef, CFDictionaryRef, void *);

static NSString *directoryPrefix(NSString *path) {
    // These keys are concatenated with filenames, NOT joined as path components.
    return [path hasSuffix:@"/"] ? path : [path stringByAppendingString:@"/"];
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 4) {
            fprintf(stderr, "usage: ane-compile INPUT.mil OUTPUT.hwx TARGET\n");
            return 2;
        }
        NSFileManager *files = NSFileManager.defaultManager;
        NSString *cwd = files.currentDirectoryPath;
        NSString *input = [@(argv[1]) stringByStandardizingPath];
        NSString *output = [@(argv[2]) stringByStandardizingPath];
        if (!input.isAbsolutePath) input = [cwd stringByAppendingPathComponent:input];
        if (!output.isAbsolutePath) output = [cwd stringByAppendingPathComponent:output];
        if (![files isReadableFileAtPath:input] || [files fileExistsAtPath:output] ||
            [files fileExistsAtPath:[output stringByAppendingString:@".additional_weights.bin"]]) {
            fprintf(stderr, "input must be readable and output must not exist\n");
            return 2;
        }
        NSError *error = nil;
        NSString *parent = output.stringByDeletingLastPathComponent;
        if (![files createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:&error]) {
            fprintf(stderr, "output directory: %s\n", error.description.UTF8String);
            return 1;
        }
        void *handle = dlopen("/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler", RTLD_NOW);
        if (!handle) {
            fprintf(stderr, "dlopen: %s\n", dlerror());
            return 1;
        }
        CompileFunction compile = (CompileFunction)dlsym(handle, "ANECCompile");
        if (!compile) {
            fprintf(stderr, "ANECCompile: %s\n", dlerror());
            return 1;
        }
        NSDictionary *network = @{
            @"NetworkSourceFileName": input.lastPathComponent,
            @"NetworkSourcePath": directoryPrefix(input.stringByDeletingLastPathComponent),
        };
        NSDictionary *options = @{
            @"InputNetworks": @[network],
            @"OutputFilePath": directoryPrefix(parent),
            @"OutputFileName": output.lastPathComponent,
        };
        int status = compile((__bridge CFDictionaryRef)options,
                             (__bridge CFDictionaryRef)@{@"TargetArchitecture": @(argv[3])}, NULL);
        NSDictionary *attributes = [files attributesOfItemAtPath:output error:&error];
        printf("os=%s requested-target=%s status=%d bytes=%llu path=%s\n",
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String,
               argv[3], status, attributes.fileSize, output.UTF8String);
        // Status zero does not establish that the requested target was selected. Inspect the HWX.
        return status == 0 && attributes.fileSize > 0 ? 0 : 1;
    }
}
