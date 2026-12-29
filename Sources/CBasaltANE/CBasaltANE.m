#import "include/CBasaltANE.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <IOKit/IOKitLib.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <fcntl.h>
#import <pthread.h>
#import <sys/stat.h>
#import <unistd.h>

// The four classes this bridge drives, resolved once.
static Class descriptorClass, modelClass, requestClass, surfaceObjectClass;
static int32_t probeResult = -1;
static char probeDetail[256];

static const char *kFrameworkPath =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

// The QoS the probes ran at. 21 is `QOS_CLASS_USER_INTERACTIVE`'s raw value;
// the sweep across 0, 9, 17, 21, 33 and 100 showed no measurable difference in
// evaluate latency, so this is the value that was verified rather than a tuned
// one.
static const unsigned kQoS = 21;

/// Runs the probe exactly once, however many threads ask.
///
/// `pthread_once` rather than a guard on the cached result: the four class
/// pointers and the result are separate writes, and a second thread reading a
/// non-negative result while the classes were still being resolved would
/// message nil and get a silent zero back.
static void runProbe(void) {
    probeDetail[0] = '\0';
    if (!dlopen(kFrameworkPath, RTLD_NOW)) {
        const char *reason = dlerror();
        strlcpy(probeDetail, reason ? reason : "dlopen failed", sizeof probeDetail);
        probeResult = 1;
        return;
    }
    descriptorClass = objc_getClass("_ANEInMemoryModelDescriptor");
    modelClass = objc_getClass("_ANEInMemoryModel");
    requestClass = objc_getClass("_ANERequest");
    surfaceObjectClass = objc_getClass("_ANEIOSurfaceObject");
    if (!descriptorClass || !modelClass || !requestClass || !surfaceObjectClass) {
        strlcpy(probeDetail,
                "AppleNeuralEngine.framework loaded but _ANEInMemoryModelDescriptor, "
                "_ANEInMemoryModel, _ANERequest or _ANEIOSurfaceObject is absent",
                sizeof probeDetail);
        probeResult = 2;
        return;
    }
    // Read-only registry matching, which needs no entitlement. A machine whose
    // neural engine is fused off has the framework and no device.
    io_service_t device =
        IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("H11ANEIn"));
    if (!device) {
        strlcpy(probeDetail, "no H11ANEIn device in the IO registry", sizeof probeDetail);
        probeResult = 3;
        return;
    }
    IOObjectRelease(device);
    probeResult = 0;
}

int32_t basalt_ane_probe(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, runProbe);
    return probeResult;
}

const char *basalt_ane_probe_detail(void) { return probeDetail; }

/// Holds every reference the model needs alive as one Objective-C object, so
/// ARC manages the graph of them and a malloc'd struct does not have to.
@interface BasaltANEModelBox : NSObject
@property(nonatomic, strong) id model;
@property(nonatomic, strong) id sharedClient;
@property(nonatomic, strong) id innerModel;
@property(nonatomic, strong) id request;
@property(nonatomic, assign) BOOL surfacesMapped;
@property(nonatomic, assign) BOOL canEvaluateDirect;
@property(nonatomic, assign) BOOL isPrecompiled;
/// `(__bridge id)IOSurfaceRef`, retained by the arrays.
@property(nonatomic, strong) NSMutableArray *inputSurfaces;
@property(nonatomic, strong) NSMutableArray *outputSurfaces;
@property(nonatomic, strong) NSMutableArray<NSNumber *> *inputCapacities;
@property(nonatomic, strong) NSMutableArray<NSNumber *> *outputCapacities;
@property(nonatomic, strong) dispatch_group_t inFlightGroup;
@property(nonatomic, strong) NSLock *evalLock;
@end

@implementation BasaltANEModelBox
- (instancetype)init {
    self = [super init];
    if (self) {
        _inFlightGroup = dispatch_group_create();
        _evalLock = [[NSLock alloc] init];
    }
    return self;
}
@end

/// Serialises every model-lifecycle call into the daemon.
///
/// Compiling, loading and unloading all go through one system service, and
/// driving them concurrently from several threads produces sporadic failures
/// with no `NSError` attached — a compile that simply returns NO. Measured:
/// sequential compiles of the same content succeed indefinitely, concurrent
/// ones fail perhaps one time in three.
///
/// Serialising costs nothing that matters. These are once-per-region
/// operations of hundreds of milliseconds; the arithmetic path, `evaluate`, is
/// deliberately *not* under this lock and stays concurrent across models.
static pthread_mutex_t lifecycleLock = PTHREAD_MUTEX_INITIALIZER;

/// Upper bound on how long any call waits for a previous asynchronous ANE submission to report
/// completion. Bounded so a firmware that never signals turns into an error, never a hang.
static const int64_t kInFlightDrainNanos = 10LL * NSEC_PER_SEC;

/// Returns YES when every in-flight async evaluation tracked by `group` completed within the bound.
static BOOL drainInFlight(dispatch_group_t group) {
    if (!group) return YES;
    return dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, kInFlightDrainNanos)) == 0;
}

static void copyError(char *buffer, size_t capacity, NSString *phase, NSError *error) {
    if (!buffer || capacity == 0) return;
    NSString *detail = error.localizedDescription ?: @"no NSError";
    strlcpy(buffer, [[NSString stringWithFormat:@"%@: %@", phase, detail] UTF8String], capacity);
}

/// A linear IOSurface of `bytes`, which is how a compiled region's liveins and
/// liveouts are handed over. One byte per element and one row keeps the surface
/// a flat buffer; the compiled program owns the interpretation of the layout.
static BOOL writeNoFollow(NSString *path, const void *bytes, size_t length) {
    int fd = open(path.fileSystemRepresentation, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return NO;
    const uint8_t *p = (const uint8_t *)bytes;
    size_t rem = length;
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        if (w <= 0) { close(fd); return NO; }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    close(fd);
    return YES;
}

static IOSurfaceRef makeSurface(size_t bytes) {
    if (bytes == 0) bytes = 1;
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth : @(bytes),
        (id)kIOSurfaceHeight : @1,
        (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bytes),
        (id)kIOSurfaceAllocSize : @(bytes),
        (id)kIOSurfacePixelFormat : @0
    });
}

BasaltANEModel *basalt_ane_model_create(
    const char *mil_text, size_t mil_length,
    const void *weights, size_t weights_length,
    const size_t *input_bytes, int32_t input_count,
    const size_t *output_bytes, int32_t output_count,
    char *error, size_t error_capacity) {
    if (basalt_ane_probe() != 0) {
        if (error && error_capacity) strlcpy(error, probeDetail, error_capacity);
        return NULL;
    }
    if (input_count <= 0 || output_count <= 0) {
        if (error && error_capacity)
            strlcpy(error, "a region needs at least one input and one output", error_capacity);
        return NULL;
    }
    if (weights_length > (size_t)UINT32_MAX) {
        if (error && error_capacity)
            strlcpy(error, "weights blob exceeds 4 GiB MILBlob uint32 size limit", error_capacity);
        return NULL;
    }
    pthread_mutex_lock(&lifecycleLock);
    @autoreleasepool {
        NSError *nsError = nil;
        NSData *milData = [NSData dataWithBytes:mil_text length:mil_length];
        // The descriptor returns nil for a nil weights dictionary even when the
        // program reads no constants, so this is never omitted.
        NSData *weightData = [NSData dataWithBytes:weights length:weights_length];
        NSDictionary *weightsDictionary =
            @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : weightData}};

        id descriptor = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
            descriptorClass, @selector(modelWithMILText:weights:optionsPlist:),
            milData, weightsDictionary, nil);
        if (!descriptor) {
            copyError(error, error_capacity, @"descriptor", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }
        id model = ((id(*)(Class, SEL, id))objc_msgSend)(
            modelClass, @selector(inMemoryModelWithDescriptor:), descriptor);
        if (!model) {
            copyError(error, error_capacity, @"model", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        // The bundle has to exist on disk under the model's own identifier, or
        // compilation fails with `verifyBundleAtPath: invalid model`.
        //
        // That identifier is a hash of the model's *content*, so two identical
        // regions want the same directory — and one finishing would delete the
        // bundle the other was still compiling from, which surfaces as
        // `issueSandboxExtensionForPath: file access failure` from whichever
        // lost. Measured: the bundle is needed only until `load` returns, after
        // which the model evaluates correctly with the directory gone. So the
        // whole window is serialised and the directory is removed inside it,
        // leaving nothing for a second caller to collide with.
        //
        NSString *identifier = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString *bundlePath =
            [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
        NSFileManager *files = NSFileManager.defaultManager;
        [files removeItemAtPath:bundlePath error:nil];

        struct stat st;
        if (mkdir(bundlePath.fileSystemRepresentation, 0700) != 0
            || lstat(bundlePath.fileSystemRepresentation, &st) != 0 || !S_ISDIR(st.st_mode)) {
            copyError(error, error_capacity, @"bundle-mkdir", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }
        NSString *weightsDir = [bundlePath stringByAppendingPathComponent:@"weights"];
        if (mkdir(weightsDir.fileSystemRepresentation, 0700) != 0
            || lstat(weightsDir.fileSystemRepresentation, &st) != 0 || !S_ISDIR(st.st_mode)) {
            [files removeItemAtPath:bundlePath error:nil];
            copyError(error, error_capacity, @"weights-mkdir", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }
        if (!writeNoFollow([bundlePath stringByAppendingPathComponent:@"model.mil"], mil_text, mil_length)
            || !writeNoFollow([weightsDir stringByAppendingPathComponent:@"weight.bin"], weights, weights_length)) {
            [files removeItemAtPath:bundlePath error:nil];
            copyError(error, error_capacity, @"bundle-write", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }
        BOOL ok = ((BOOL(*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(
            model, @selector(compileWithQoS:options:error:), kQoS, @{}, &nsError);
        NSString *phase = @"compile";
        if (ok) {
            phase = @"load";
            ok = ((BOOL(*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(
                model, @selector(loadWithQoS:options:error:), kQoS, @{}, &nsError);
        }
        [files removeItemAtPath:bundlePath error:nil];

        if (!ok) {
            copyError(error, error_capacity, phase, nsError);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        BasaltANEModelBox *box = [BasaltANEModelBox new];
        box.model = model;
        box.inputSurfaces = [NSMutableArray arrayWithCapacity:input_count];
        box.outputSurfaces = [NSMutableArray arrayWithCapacity:output_count];
        box.inputCapacities = [NSMutableArray arrayWithCapacity:input_count];
        box.outputCapacities = [NSMutableArray arrayWithCapacity:output_count];

        NSMutableArray *wrappedInputs = NSMutableArray.new, *inputIndices = NSMutableArray.new;
        NSMutableArray *wrappedOutputs = NSMutableArray.new, *outputIndices = NSMutableArray.new;
        for (int32_t index = 0; index < input_count; index++) {
            IOSurfaceRef surface = makeSurface(input_bytes[index]);
            // Zero once, so a per-token write only has to touch the real rows
            // and the padding between them can never hold a previous token's
            // bytes for a reduction over the innermost axis to fold in.
            if (IOSurfaceLock(surface, 0, NULL) == kIOReturnSuccess) {
                void *base = IOSurfaceGetBaseAddress(surface);
                if (base) memset(base, 0, input_bytes[index]);
                IOSurfaceUnlock(surface, 0, NULL);
            }
            [box.inputSurfaces addObject:CFBridgingRelease(surface)];
            [box.inputCapacities addObject:@(input_bytes[index])];
            [wrappedInputs addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                                         surfaceObjectClass, @selector(objectWithIOSurface:),
                                         surface)];
            [inputIndices addObject:@(index)];
        }
        for (int32_t index = 0; index < output_count; index++) {
            IOSurfaceRef surface = makeSurface(output_bytes[index]);
            [box.outputSurfaces addObject:CFBridgingRelease(surface)];
            [box.outputCapacities addObject:@(output_bytes[index])];
            [wrappedOutputs addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                                          surfaceObjectClass, @selector(objectWithIOSurface:),
                                          surface)];
            [outputIndices addObject:@(index)];
        }
        // `perfStats:` is an array, one entry per procedure, and `-[_ANERequest
        // validate]` sends it `-count`. Passing a bare stats object raises
        // "unrecognized selector"; nil is correct when stats are not wanted.
        box.request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            requestClass,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:
                                       procedureIndex:),
            wrappedInputs, inputIndices, wrappedOutputs, outputIndices, nil, nil, @0);
        if (!box.request) {
            copyError(error, error_capacity, @"request", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }
        SEL connSel = @selector(sharedConnection);
        SEL innerSel = @selector(model);
        SEL mapSel = @selector(mapIOSurfacesWithModel:request:cacheInference:error:);
        SEL directSel = @selector(doEvaluateDirectWithModel:options:request:qos:error:);
        if ([model respondsToSelector:connSel] && [model respondsToSelector:innerSel]) {
            id client = ((id(*)(id, SEL))objc_msgSend)(model, connSel);
            id inner = ((id(*)(id, SEL))objc_msgSend)(model, innerSel);
            if (client && inner && [client respondsToSelector:mapSel]
                && [client respondsToSelector:directSel]) {
                NSError *mapErr = nil;
                BOOL mapped = ((BOOL(*)(id, SEL, id, id, BOOL, NSError **))objc_msgSend)(
                    client, mapSel, inner, box.request, YES, &mapErr);
                if (mapped) {
                    box.sharedClient = client;
                    box.innerModel = inner;
                    box.surfacesMapped = YES;
                    box.canEvaluateDirect = YES;
                }
            }
        }
        BasaltANEModel *handle = (BasaltANEModel *)CFBridgingRetain(box);
        pthread_mutex_unlock(&lifecycleLock);
        return handle;
    }
}

/// Locks a surface, runs `body` over its base address, unlocks it.
///
/// `span` is the surface bytes the caller will touch, checked against the
/// allocation so a wrong row geometry is a returned status rather than a fault.
static int32_t withSurface(NSArray *surfaces, NSArray<NSNumber *> *capacities, int32_t index,
                           size_t span, uint32_t lockOptions, void (^body)(void *base)) {
    if (index < 0 || (NSUInteger)index >= surfaces.count) return 1;
    if (span > capacities[index].unsignedLongValue) return 2;
    IOSurfaceRef surface = (__bridge IOSurfaceRef)surfaces[index];
    if (IOSurfaceLock(surface, lockOptions, NULL) != kIOReturnSuccess) return 3;
    void *base = IOSurfaceGetBaseAddress(surface);
    if (base) body(base);
    IOSurfaceUnlock(surface, lockOptions, NULL);
    return base ? 0 : 4;
}

/// Bytes of the surface a strided copy will reach.
///
/// The last row is only `row_bytes` long, not a whole stride, so using
/// `row_count * row_stride` here would reject a correctly-sized surface.
static size_t strideSpan(size_t row_bytes, size_t row_stride, size_t row_count) {
    if (row_count == 0) return 0;
    return (row_count - 1) * row_stride + row_bytes;
}

int32_t basalt_ane_model_write_input(
    BasaltANEModel *model, int32_t index, const void *source,
    size_t row_bytes, size_t row_stride, size_t row_count) {
    if (!model || !source || row_stride < row_bytes) return 1;
    BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
    return withSurface(box.inputSurfaces, box.inputCapacities, index,
                       strideSpan(row_bytes, row_stride, row_count), 0, ^(void *base) {
                           // The padding between rows was zeroed at creation and
                           // nothing but this function writes the surface, so it
                           // is still zero and is deliberately not touched.
                           if (row_stride == row_bytes) {
                               memcpy(base, source, row_bytes * row_count);
                               return;
                           }
                           for (size_t row = 0; row < row_count; row++) {
                               memcpy((uint8_t *)base + row * row_stride,
                                      (const uint8_t *)source + row * row_bytes, row_bytes);
                           }
                       });
}

int32_t basalt_ane_model_read_output(
    BasaltANEModel *model, int32_t index, void *destination,
    size_t row_bytes, size_t row_stride, size_t row_count) {
    if (!model || !destination || row_stride < row_bytes) return 1;
    BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
    return withSurface(box.outputSurfaces, box.outputCapacities, index,
                       strideSpan(row_bytes, row_stride, row_count), kIOSurfaceLockReadOnly,
                       ^(void *base) {
                           if (row_stride == row_bytes) {
                               memcpy(destination, base, row_bytes * row_count);
                               return;
                           }
                           for (size_t row = 0; row < row_count; row++) {
                               memcpy((uint8_t *)destination + row * row_bytes,
                                      (const uint8_t *)base + row * row_stride, row_bytes);
                           }
                       });
}

int32_t basalt_ane_model_evaluate(BasaltANEModel *model, char *error, size_t error_capacity) {
    if (!model) return 1;
    @autoreleasepool {
        BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
        [box.evalLock lock];
        if (!drainInFlight(box.inFlightGroup)) {
            [box.evalLock unlock];
            copyError(error, error_capacity, @"evaluate: previous async evaluation never completed", nil);
            return 5;
        }
        int32_t rc = 0;
        NSError *nsError = nil;
        if (box.canEvaluateDirect && box.sharedClient && box.innerModel) {
            BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(
                box.sharedClient, @selector(doEvaluateDirectWithModel:options:request:qos:error:),
                box.innerModel, @{}, box.request, kQoS, &nsError);
            if (ok) {
                [box.evalLock unlock];
                return 0;
            }
            box.canEvaluateDirect = NO;
            nsError = nil;
        }
        if (box.isPrecompiled && box.sharedClient && box.innerModel) {
            BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(
                box.sharedClient, @selector(evaluateWithModel:options:request:qos:error:),
                box.innerModel, @{}, box.request, kQoS, &nsError);
            if (!ok) {
                copyError(error, error_capacity, @"evaluate_precompiled", nsError);
                rc = 2;
            }
        } else {
            BOOL ok = ((BOOL(*)(id, SEL, unsigned, id, id, NSError **))objc_msgSend)(
                box.model, @selector(evaluateWithQoS:options:request:error:), kQoS, @{},
                box.request, &nsError);
            if (!ok) {
                copyError(error, error_capacity, @"evaluate", nsError);
                rc = 2;
            }
        }
        [box.evalLock unlock];
        return rc;
    }
}

int32_t basalt_ane_model_uses_direct_evaluate(const BasaltANEModel *model) {
    if (!model) return 0;
    BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
    return box.canEvaluateDirect ? 1 : 0;
}

void *basalt_ane_model_surface_base(
    const BasaltANEModel *model, int32_t is_output, int32_t index, size_t *out_alloc_size
) {
    if (!model) return NULL;
    BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
    NSArray *arr = is_output ? box.outputSurfaces : box.inputSurfaces;
    if (index < 0 || (NSUInteger)index >= arr.count) return NULL;
    IOSurfaceRef surface = (__bridge IOSurfaceRef)arr[index];
    if (out_alloc_size) *out_alloc_size = IOSurfaceGetAllocSize(surface);
    return IOSurfaceGetBaseAddress(surface);
}

void *basalt_ane_model_surface_retain_use(
    const BasaltANEModel *model, int32_t is_output, int32_t index
) {
    if (!model) return NULL;
    BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
    NSArray *arr = is_output ? box.outputSurfaces : box.inputSurfaces;
    if (index < 0 || (NSUInteger)index >= arr.count) return NULL;
    IOSurfaceRef surface = (__bridge IOSurfaceRef)arr[index];
    CFRetain(surface);
    IOSurfaceIncrementUseCount(surface);
    return (void *)surface;
}

void basalt_ane_surface_release_use(void *retained_surface) {
    if (!retained_surface) return;
    IOSurfaceRef surface = (IOSurfaceRef)retained_surface;
    IOSurfaceDecrementUseCount(surface);
    CFRelease(surface);
}

@interface BasaltANESharedEventBox : NSObject
@property (nonatomic, strong) id ioWaitEvent;
@property (nonatomic, strong) id ioSignalEvent;
@property (nonatomic, strong) id mtlWaitEvent;
@property (nonatomic, strong) id mtlSignalEvent;
@property (nonatomic, strong) dispatch_semaphore_t completionSemaphore;
@property (nonatomic, strong) dispatch_group_t inFlightGroup;
@end

@implementation BasaltANESharedEventBox
- (instancetype)init {
    self = [super init];
    if (self) {
        _inFlightGroup = dispatch_group_create();
    }
    return self;
}
@end

BasaltANESharedEventPair *basalt_ane_shared_event_pair_create(void *mtl_device) {
    if (!mtl_device) return NULL;
    @autoreleasepool {
        Class ioEvCls = objc_getClass("IOSurfaceSharedEvent");
        Class evCls = objc_getClass("_ANESharedEvents");
        Class waitCls = objc_getClass("_ANESharedWaitEvent");
        Class sigCls = objc_getClass("_ANESharedSignalEvent");
        if (!ioEvCls || !evCls || !waitCls || !sigCls) return NULL;
        id dev = (__bridge id)mtl_device;
        SEL newFromPort = @selector(newSharedEventWithMachPort:);
        if (![dev respondsToSelector:newFromPort]) return NULL;

        id ioWait = [[ioEvCls alloc] init];
        id ioSig = [[ioEvCls alloc] init];
        if (!ioWait || !ioSig) return NULL;
        mach_port_t pWait = ((mach_port_t(*)(id, SEL))objc_msgSend)(ioWait, @selector(eventPort));
        mach_port_t pSig = ((mach_port_t(*)(id, SEL))objc_msgSend)(ioSig, @selector(eventPort));
        void *rawW = ((void *(*)(id, SEL, mach_port_t))objc_msgSend)(dev, newFromPort, pWait);
        void *rawS = ((void *(*)(id, SEL, mach_port_t))objc_msgSend)(dev, newFromPort, pSig);
        if (!rawW || !rawS) {
            if (rawW) CFRelease(rawW);
            if (rawS) CFRelease(rawS);
            return NULL;
        }
        BasaltANESharedEventBox *box = [[BasaltANESharedEventBox alloc] init];
        box.ioWaitEvent = ioWait;
        box.ioSignalEvent = ioSig;
        box.mtlWaitEvent = (__bridge_transfer id)rawW;
        box.mtlSignalEvent = (__bridge_transfer id)rawS;
        box.completionSemaphore = dispatch_semaphore_create(0);
        return (BasaltANESharedEventPair *)CFBridgingRetain(box);
    }
}

void *basalt_ane_shared_event_wait_metal(const BasaltANESharedEventPair *pair) {
    if (!pair) return NULL;
    BasaltANESharedEventBox *box = (__bridge BasaltANESharedEventBox *)pair;
    return (__bridge void *)box.mtlWaitEvent;
}

void *basalt_ane_shared_event_signal_metal(const BasaltANESharedEventPair *pair) {
    if (!pair) return NULL;
    BasaltANESharedEventBox *box = (__bridge BasaltANESharedEventBox *)pair;
    return (__bridge void *)box.mtlSignalEvent;
}

int32_t basalt_ane_model_evaluate_async_events(
    BasaltANEModel *model, BasaltANESharedEventPair *pair, uint64_t wait_value,
    uint64_t signal_value, char *error, size_t error_capacity
) {
    if (!model || !pair) return 1;
    @autoreleasepool {
        BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
        BasaltANESharedEventBox *evBox = (__bridge BasaltANESharedEventBox *)pair;
        if (!box.canEvaluateDirect || !box.sharedClient || !box.innerModel) {
            copyError(error, error_capacity, @"shared-events require direct ANE evaluation", nil);
            return 2;
        }
        Class evCls = objc_getClass("_ANESharedEvents");
        Class waitCls = objc_getClass("_ANESharedWaitEvent");
        Class sigCls = objc_getClass("_ANESharedSignalEvent");
        if (!evCls || !waitCls || !sigCls) return 3;

        [box.evalLock lock];
        // Wait for any previous async submission on this same _ANERequest before mutating
        // sharedEvents / completionHandler on box.request.
        if (!drainInFlight(box.inFlightGroup)) {
            [box.evalLock unlock];
            copyError(error, error_capacity,
                      @"evaluate_async_events: previous async evaluation never completed", nil);
            return 5;
        }

        id waitObj = ((id(*)(Class, SEL, uint64_t, id))objc_msgSend)(
            waitCls, @selector(waitEventWithValue:sharedEvent:), wait_value, evBox.ioWaitEvent);
        // eventType = 0 is verified on macOS 27.2.1 (26B131) to signal in ANE firmware on completion.
        id sigObj = ((id(*)(Class, SEL, uint64_t, uint32_t, int64_t, id))objc_msgSend)(
            sigCls, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
            signal_value, 0, 0, evBox.ioSignalEvent);
        id sharedEv = ((id(*)(Class, SEL, id, id))objc_msgSend)(
            evCls, @selector(sharedEventsWithSignalEvents:waitEvents:), @[sigObj], @[waitObj]);

        ((void(*)(id, SEL, id))objc_msgSend)(box.request, @selector(setSharedEvents:), sharedEv);
        // Strongly retain box & evBox inside the completion block so neither the mapped IOSurfaces
        // nor the IOSurfaceSharedEvent/MTLSharedEvent objects can ever be torn down while ANE
        // firmware is still executing.
        dispatch_group_t modelGroup = box.inFlightGroup;
        dispatch_group_t eventGroup = evBox.inFlightGroup;
        dispatch_semaphore_t sem = evBox.completionSemaphore;
        dispatch_group_enter(modelGroup);
        dispatch_group_enter(eventGroup);
        void (^handler)(BOOL, NSError *) = ^(BOOL ok, NSError *cbErr) {
            (void)ok;
            (void)cbErr;
            (void)box;
            (void)evBox;
            dispatch_semaphore_signal(sem);
            dispatch_group_leave(eventGroup);
            dispatch_group_leave(modelGroup);
        };
        ((void(*)(id, SEL, id))objc_msgSend)(box.request, @selector(setCompletionHandler:), handler);

        NSDictionary *opts = @{
            @"kANEFDisableIOFencesUseSharedEventsKey": @YES,
            @"kANEFEnableFWToFWSignal": @YES
        };
        NSError * __autoreleasing nsError = nil;
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError * __autoreleasing *))objc_msgSend)(
            box.sharedClient, @selector(doEvaluateDirectWithModel:options:request:qos:error:),
            box.innerModel, opts, box.request, kQoS, &nsError);
        [box.evalLock unlock];
        if (!ok) {
            dispatch_group_leave(eventGroup);
            dispatch_group_leave(modelGroup);
            copyError(error, error_capacity, @"evaluate_async_events", nsError);
            return 4;
        }
        return 0;
    }
}

int32_t basalt_ane_shared_event_wait_completion(BasaltANESharedEventPair *pair, uint64_t timeout_ms) {
    if (!pair) return 1;
    BasaltANESharedEventBox *box = (__bridge BasaltANESharedEventBox *)pair;
    dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout_ms * NSEC_PER_MSEC));
    return dispatch_semaphore_wait(box.completionSemaphore, deadline) == 0 ? 0 : 1;
}

int32_t basalt_ane_model_wait_idle(BasaltANEModel *model, uint64_t timeout_ms) {
    if (!model) return 0;
    BasaltANEModelBox *box = (__bridge BasaltANEModelBox *)model;
    dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout_ms * NSEC_PER_MSEC));
    return dispatch_group_wait(box.inFlightGroup, deadline) == 0 ? 0 : 1;
}

void basalt_ane_shared_event_pair_destroy(BasaltANESharedEventPair *pair) {
    if (!pair) return;
    BasaltANESharedEventBox *peeking = (__bridge BasaltANESharedEventBox *)pair;
    if (!drainInFlight(peeking.inFlightGroup)) {
        // The firmware may still signal these events. Releasing them now would let IOGPUFamily
        // touch a freed MTLSharedEvent, which is a kernel panic, not an error: leak deliberately.
        return;
    }
    @autoreleasepool {
        (void)CFBridgingRelease(pair);
    }
}

void basalt_ane_model_destroy(BasaltANEModel *model) {
    if (!model) return;
    {
        BasaltANEModelBox *peeking = (__bridge BasaltANEModelBox *)model;
        if (!drainInFlight(peeking.inFlightGroup)) {
            // Unmapping IOSurfaces the ANE is still executing on is a kernel use-after-free.
            // Leaking one model is strictly better than panicking the machine.
            return;
        }
    }
    // Under the same lock as creation: an unload racing another model's compile
    // is one of the ways the daemon returns a bare NO.
    pthread_mutex_lock(&lifecycleLock);
    @autoreleasepool {
        BasaltANEModelBox *box = CFBridgingRelease(model);
        if (box.request) {
            ((void(*)(id, SEL, id))objc_msgSend)(box.request, @selector(setSharedEvents:), nil);
            ((void(*)(id, SEL, id))objc_msgSend)(box.request, @selector(setCompletionHandler:), nil);
        }
        SEL unmapSel = @selector(unmapIOSurfacesWithModel:request:);
        if (box.surfacesMapped && box.sharedClient && box.innerModel
            && [box.sharedClient respondsToSelector:unmapSel]) {
            ((void(*)(id, SEL, id, id))objc_msgSend)(
                box.sharedClient, unmapSel, box.innerModel, box.request);
        }
        NSError *unloadError = nil;
        if (box.isPrecompiled && box.sharedClient && box.innerModel) {
            ((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(
                box.sharedClient, @selector(unloadModel:options:qos:error:),
                box.innerModel, @{}, kQoS, &unloadError);
        } else {
            // No bundle to clean up: it was removed as soon as `load` returned,
            // which is the last moment anything reads it.
            ((BOOL(*)(id, SEL, unsigned, NSError **))objc_msgSend)(
                box.model, @selector(unloadWithQoS:error:), kQoS, &unloadError);
        }
    }
    pthread_mutex_unlock(&lifecycleLock);
}

int32_t basalt_ane_hwx_parse_arch(const char *subtype) {
    if (!subtype || !subtype[0]) return BASALT_ANE_ARCH_UNKNOWN;
    char lower[32];
    size_t n = 0;
    while (subtype[n] && n < sizeof(lower) - 1) {
        char c = subtype[n];
        lower[n] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
        n++;
    }
    lower[n] = '\0';
    if (strncmp(lower, "h19", 3) == 0) return BASALT_ANE_ARCH_H18G;
    if (strncmp(lower, "h18g", 4) == 0 || strncmp(lower, "h18s", 4) == 0
        || strncmp(lower, "h18d", 4) == 0 || strncmp(lower, "h18c", 4) == 0) {
        return BASALT_ANE_ARCH_H18G;
    }
    if (strncmp(lower, "h18", 3) == 0) return BASALT_ANE_ARCH_H18;
    if (strncmp(lower, "h17", 3) == 0) return BASALT_ANE_ARCH_H17G;
    if (strncmp(lower, "h16", 3) == 0) return BASALT_ANE_ARCH_H16G;
    if (strncmp(lower, "h15", 3) == 0) return BASALT_ANE_ARCH_H15G;
    if (strncmp(lower, "h14", 3) == 0) return BASALT_ANE_ARCH_H14G;
    if (strncmp(lower, "h13", 3) == 0) return BASALT_ANE_ARCH_H13G;
    return BASALT_ANE_ARCH_UNKNOWN;
}

int32_t basalt_ane_hwx_is_dual_page(int32_t arch) {
    return arch == BASALT_ANE_ARCH_H18G ? 1 : 0;
}

static NSString *anecTargetStringForArch(int32_t arch) {
    switch (arch) {
        case BASALT_ANE_ARCH_H14G: return @"h14g";
        case BASALT_ANE_ARCH_H15G: return @"h15g";
        case BASALT_ANE_ARCH_H16G: return @"h16g";
        case BASALT_ANE_ARCH_H17G: return @"h17g";
        case BASALT_ANE_ARCH_H18:  return @"h18";
        case BASALT_ANE_ARCH_H18G: return @"h18g";
        default: return nil;
    }
}

int32_t basalt_ane_hwx_host_arch(void) {
    if (basalt_ane_probe() != 0) return BASALT_ANE_ARCH_UNKNOWN;
    @autoreleasepool {
        Class devCls = objc_getClass("_ANEDeviceInfo");
        if (!devCls || ![devCls respondsToSelector:@selector(aneSubTypeAndVariant)]) {
            return BASALT_ANE_ARCH_UNKNOWN;
        }
        NSString *sub = ((id(*)(Class, SEL))objc_msgSend)(devCls, @selector(aneSubTypeAndVariant));
        if (!sub) return BASALT_ANE_ARCH_UNKNOWN;
        return basalt_ane_hwx_parse_arch(sub.UTF8String);
    }
}

static int32_t gPrecompiledSupported = -1;

static void probePrecompiledHWX(void) {
    int32_t arch = basalt_ane_hwx_host_arch();
    if (arch != BASALT_ANE_ARCH_H14G && arch != BASALT_ANE_ARCH_H15G
        && arch != BASALT_ANE_ARCH_H16G && arch != BASALT_ANE_ARCH_H17G
        && arch != BASALT_ANE_ARCH_H18G) {
        gPrecompiledSupported = 0;
        return;
    }
    /* On M2/M3 (`h14g`/`h15g`), synthesize a minimal 64×64 S=16 FP16 HWX via our NEON compiler;
       on M4/M5/M6 (`h16g`/`h17g`/`h18g` dual-page HWX), compile a tiny add MIL via `ANECCompile`
       and verify live `_ANEClient` acceptance without code-57 refusal. */
    uint8_t *hwx = NULL;
    size_t hwxLen = 0;
    size_t surfBytes = 64 * 64; /* stride64=64 for S=16, 64 channels */
    if (arch == BASALT_ANE_ARCH_H14G || arch == BASALT_ANE_ARCH_H15G) {
        const int32_t cin = 64, cout = 64, seq = 16;
        uint16_t *w = calloc((size_t)cin * (size_t)cout, sizeof(uint16_t));
        size_t cap = basalt_ane_hwx_estimate_bytes(cin, cout, seq, BASALT_ANE_WEIGHT_FP16, BASALT_ANE_ACT_NONE);
        hwx = malloc(cap);
        if (!w || !hwx) {
            free(w);
            free(hwx);
            gPrecompiledSupported = 0;
            return;
        }
        int32_t rc = basalt_ane_hwx_compile_dense(
            arch, cin, cout, seq, BASALT_ANE_WEIGHT_FP16, BASALT_ANE_ACT_NONE,
            w, NULL, NULL, hwx, cap, &hwxLen);
        free(w);
        if (rc != 0) {
            free(hwx);
            gPrecompiledSupported = 0;
            return;
        }
    } else {
        static const char kProbeMIL[] =
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n"
            "{\n"
            "  func main<ios18>(tensor<fp16, [1, 64, 1, 16]> x) {\n"
            "    tensor<fp16, [1, 64, 1, 16]> y = add(x=x, y=x)[name=string(\"y\")];\n"
            "  } -> (y);\n"
            "}\n";
        char compErr[256] = {0};
        if (basalt_ane_compile_mil_to_hwx(
                kProbeMIL, sizeof(kProbeMIL) - 1, NULL, 0, &hwx, &hwxLen, compErr, sizeof compErr) != 0) {
            gPrecompiledSupported = 0;
            return;
        }
    }
    char err[256] = {0};
    BasaltANEModel *probeModel = basalt_ane_model_create_hwx(
        hwx, hwxLen, &surfBytes, 1, &surfBytes, 1, err, sizeof err);
    free(hwx);
    if (probeModel) {
        basalt_ane_model_destroy(probeModel);
        gPrecompiledSupported = 1;
    } else {
        gPrecompiledSupported = 0;
    }
}

int32_t basalt_ane_hwx_precompiled_supported(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, probePrecompiledHWX);
    return gPrecompiledSupported == 1 ? 1 : 0;
}

typedef int (*BasaltANECCompileFn)(CFDictionaryRef, CFDictionaryRef, void *, void *);

int32_t basalt_ane_compile_mil_to_hwx(
    const char *mil_text, size_t mil_length,
    const void *weights, size_t weights_length,
    uint8_t **out_hwx, size_t *out_hwx_length,
    char *error, size_t error_capacity
) {
    if (!mil_text || mil_length == 0 || !out_hwx || !out_hwx_length) {
        copyError(error, error_capacity, @"anec-invalid-args", nil);
        return 1;
    }
    *out_hwx = NULL;
    *out_hwx_length = 0;
    int32_t arch = basalt_ane_hwx_host_arch();
    NSString *target = anecTargetStringForArch(arch);
    if (!target) {
        copyError(error, error_capacity, @"anec-unsupported-arch", nil);
        return 2;
    }
    static BasaltANECCompileFn compileFn = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        void *handle = dlopen(
            "/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler", RTLD_NOW);
        if (handle) compileFn = (BasaltANECCompileFn)dlsym(handle, "ANECCompile");
    });
    if (!compileFn) {
        copyError(error, error_capacity, @"anec-symbol-missing", nil);
        return 3;
    }

    pthread_mutex_lock(&lifecycleLock);
    @autoreleasepool {
        NSFileManager *fm = NSFileManager.defaultManager;
        NSString *root = [NSTemporaryDirectory()
            stringByAppendingPathComponent:[NSString stringWithFormat:@"basalt-anec-%@",
                                                                      NSUUID.UUID.UUIDString]];
        NSString *inDir = [[root stringByAppendingPathComponent:@"in"] stringByAppendingString:@"/"];
        NSString *wDir = [inDir stringByAppendingPathComponent:@"weights"];
        NSString *outDir = [[root stringByAppendingPathComponent:@"out"] stringByAppendingString:@"/"];
        NSError *fsErr = nil;
        if (![fm createDirectoryAtPath:wDir withIntermediateDirectories:YES attributes:nil error:&fsErr]
            || ![fm createDirectoryAtPath:outDir withIntermediateDirectories:YES attributes:nil error:&fsErr]) {
            [fm removeItemAtPath:root error:nil];
            copyError(error, error_capacity, @"anec-mkdir", fsErr);
            pthread_mutex_unlock(&lifecycleLock);
            return 4;
        }
        if (!writeNoFollow([inDir stringByAppendingPathComponent:@"model.mil"], mil_text, mil_length)) {
            [fm removeItemAtPath:root error:nil];
            copyError(error, error_capacity, @"anec-write-mil", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return 5;
        }
        if (weights && weights_length > 0) {
            if (!writeNoFollow([wDir stringByAppendingPathComponent:@"weight.bin"], weights, weights_length)) {
                [fm removeItemAtPath:root error:nil];
                copyError(error, error_capacity, @"anec-write-weights", nil);
                pthread_mutex_unlock(&lifecycleLock);
                return 6;
            }
        }
        NSDictionary *params = @{
            @"InputNetworks": @[@{@"NetworkPlistName": @"model.mil", @"NetworkPlistPath": inDir}],
            @"OutputFilePath": outDir,
            @"OutputFileName": @"model.hwx",
        };
        NSDictionary *opts = @{@"TargetArchitecture": target};
        int st = compileFn((__bridge CFDictionaryRef)params, (__bridge CFDictionaryRef)opts, NULL, NULL);
        NSData *hwxData = (st == 0)
            ? [NSData dataWithContentsOfFile:[outDir stringByAppendingPathComponent:@"model.hwx"]]
            : nil;
        [fm removeItemAtPath:root error:nil];
        if (st != 0 || !hwxData || hwxData.length < 0xc000) {
            copyError(error, error_capacity, @"anec-compile", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return 7;
        }
        uint8_t *copy = malloc(hwxData.length);
        if (!copy) {
            copyError(error, error_capacity, @"anec-oom", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return 8;
        }
        memcpy(copy, hwxData.bytes, hwxData.length);
        *out_hwx = copy;
        *out_hwx_length = hwxData.length;
        pthread_mutex_unlock(&lifecycleLock);
        return 0;
    }
}

BasaltANEModel *basalt_ane_model_create_hwx(
    const uint8_t *hwx_bytes, size_t hwx_length,
    const size_t *input_bytes, int32_t input_count,
    const size_t *output_bytes, int32_t output_count,
    char *error, size_t error_capacity
) {
    if (!hwx_bytes || hwx_length < 0xc000 || input_count <= 0 || output_count <= 0
        || !input_bytes || !output_bytes) {
        copyError(error, error_capacity, @"hwx-invalid-args", nil);
        return NULL;
    }
    if (basalt_ane_probe() != 0) {
        copyError(error, error_capacity, @"probe", nil);
        return NULL;
    }
    pthread_mutex_lock(&lifecycleLock);
    @autoreleasepool {
        Class aneModelClass = objc_getClass("_ANEModel");
        Class aneClientClass = objc_getClass("_ANEClient");
        if (!aneModelClass || !aneClientClass) {
            copyError(error, error_capacity, @"hwx-classes-missing", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }
        id client = ((id(*)(Class, SEL))objc_msgSend)(aneClientClass, @selector(sharedConnection));
        if (!client) {
            copyError(error, error_capacity, @"hwx-client", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        NSString *fileName = [NSString stringWithFormat:@"basalt-hwx-%@.hwx", NSUUID.UUID.UUIDString];
        NSString *hwxPath = [NSTemporaryDirectory() stringByAppendingPathComponent:fileName];
        if (!writeNoFollow(hwxPath, hwx_bytes, hwx_length)) {
            copyError(error, error_capacity, @"hwx-write", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        id inner = ((id(*)(Class, SEL, id, id))objc_msgSend)(
            aneModelClass, @selector(modelAtURL:key:),
            [NSURL fileURLWithPath:hwxPath], @"basalt");
        if (!inner) {
            [NSFileManager.defaultManager removeItemAtPath:hwxPath error:nil];
            copyError(error, error_capacity, @"hwx-model", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        NSDictionary *loadOpts = @{
            @"kANEFModelType": @"kANEFModelPreCompiled",
            @"kANEFPerformanceStatsMask": @(0x7f),
            @"kANEFModelLoadPerformanceStats": @1,
        };
        NSError *nsError = nil;
        BOOL loaded = ((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(
            client, @selector(loadModel:options:qos:error:), inner, loadOpts, kQoS, &nsError);
        [NSFileManager.defaultManager removeItemAtPath:hwxPath error:nil];
        if (!loaded) {
            copyError(error, error_capacity, @"hwx-load", nsError);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        BasaltANEModelBox *box = [BasaltANEModelBox new];
        box.isPrecompiled = YES;
        box.sharedClient = client;
        box.innerModel = inner;
        box.model = inner;
        box.inputSurfaces = [NSMutableArray arrayWithCapacity:input_count];
        box.outputSurfaces = [NSMutableArray arrayWithCapacity:output_count];
        box.inputCapacities = [NSMutableArray arrayWithCapacity:input_count];
        box.outputCapacities = [NSMutableArray arrayWithCapacity:output_count];

        NSMutableArray *wrappedInputs = NSMutableArray.new, *inputIndices = NSMutableArray.new;
        NSMutableArray *wrappedOutputs = NSMutableArray.new, *outputIndices = NSMutableArray.new;
        for (int32_t index = 0; index < input_count; index++) {
            IOSurfaceRef surface = makeSurface(input_bytes[index]);
            if (IOSurfaceLock(surface, 0, NULL) == kIOReturnSuccess) {
                void *base = IOSurfaceGetBaseAddress(surface);
                if (base) memset(base, 0, input_bytes[index]);
                IOSurfaceUnlock(surface, 0, NULL);
            }
            [box.inputSurfaces addObject:CFBridgingRelease(surface)];
            [box.inputCapacities addObject:@(input_bytes[index])];
            [wrappedInputs addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                                         surfaceObjectClass, @selector(objectWithIOSurface:),
                                         surface)];
            [inputIndices addObject:@(index)];
        }
        for (int32_t index = 0; index < output_count; index++) {
            IOSurfaceRef surface = makeSurface(output_bytes[index]);
            [box.outputSurfaces addObject:CFBridgingRelease(surface)];
            [box.outputCapacities addObject:@(output_bytes[index])];
            [wrappedOutputs addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                                          surfaceObjectClass, @selector(objectWithIOSurface:),
                                          surface)];
            [outputIndices addObject:@(index)];
        }
        box.request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            requestClass,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:
                                       procedureIndex:),
            wrappedInputs, inputIndices, wrappedOutputs, outputIndices, nil, nil, @0);
        if (!box.request) {
            NSError *uErr = nil;
            ((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(
                client, @selector(unloadModel:options:qos:error:), inner, @{}, kQoS, &uErr);
            copyError(error, error_capacity, @"hwx-request", nil);
            pthread_mutex_unlock(&lifecycleLock);
            return NULL;
        }

        SEL mapSel = @selector(mapIOSurfacesWithModel:request:cacheInference:error:);
        SEL directSel = @selector(doEvaluateDirectWithModel:options:request:qos:error:);
        if ([client respondsToSelector:mapSel] && [client respondsToSelector:directSel]) {
            NSError *mapErr = nil;
            BOOL mapped = ((BOOL(*)(id, SEL, id, id, BOOL, NSError **))objc_msgSend)(
                client, mapSel, inner, box.request, YES, &mapErr);
            if (mapped) {
                box.surfacesMapped = YES;
                box.canEvaluateDirect = YES;
            }
        }
        BasaltANEModel *handle = (BasaltANEModel *)CFBridgingRetain(box);
        pthread_mutex_unlock(&lifecycleLock);
        return handle;
    }
}
