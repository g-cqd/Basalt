#include "include/CBasaltMeter.h"

#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>

// IOReport's C interface is exported by libIOReport.dylib and declared in no
// SDK header, so the entry points used here are declared by hand. Read-only
// sampling; nothing below opens a device or takes a lock.
typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(
    CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern IOReportSubscriptionRef IOReportCreateSubscription(
    void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(
    IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern void IOReportIterate(CFDictionaryRef, int (^)(CFDictionaryRef));
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef);
extern int32_t IOReportChannelGetFormat(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern uint64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);

struct BasaltMeter {
    IOReportSubscriptionRef subscription;
    CFMutableDictionaryRef channels;
    CFDictionaryRef opening;
    double startedAt;
};

double basalt_meter_now(void) {
    static mach_timebase_info_data_t timebase;
    if (!timebase.denom) mach_timebase_info(&timebase);
    return (double)mach_absolute_time() * timebase.numer / timebase.denom * 1e-9;
}

static void copyName(CFStringRef string, char *buffer, size_t capacity) {
    if (!string || !CFStringGetCString(string, buffer, capacity, kCFStringEncodingUTF8)) {
        buffer[0] = '\0';
    }
}

BasaltMeter *basalt_meter_start(void) {
    CFMutableDictionaryRef channels = IOReportCopyChannelsInGroup(CFSTR("PMP"), NULL, 0, 0, 0);
    if (!channels) return NULL;
    CFMutableDictionaryRef subscribed = NULL;
    IOReportSubscriptionRef subscription =
        IOReportCreateSubscription(NULL, channels, &subscribed, 0, NULL);
    if (!subscription) {
        CFRelease(channels);
        return NULL;
    }
    BasaltMeter *meter = calloc(1, sizeof *meter);
    meter->subscription = subscription;
    meter->channels = subscribed ? subscribed : channels;
    meter->opening = IOReportCreateSamples(meter->subscription, meter->channels, NULL);
    meter->startedAt = basalt_meter_now();
    return meter;
}

BasaltMeterSample basalt_meter_stop(BasaltMeter *meter) {
    BasaltMeterSample sample;
    memset(&sample, 0, sizeof sample);
    if (!meter) return sample;
    sample.seconds = basalt_meter_now() - meter->startedAt;
    if (!meter->opening) {
        free(meter);
        return sample;
    }
    CFDictionaryRef closing = IOReportCreateSamples(meter->subscription, meter->channels, NULL);
    CFDictionaryRef delta = IOReportCreateSamplesDelta(meter->opening, closing, NULL);

    __block double ane = 0, gpu = 0, dram = 0, cpu = 0;
    __block double readBytes = 0, writeBytes = 0;
    __block uint64_t aneEvents = 0;
    IOReportIterate(delta, ^int(CFDictionaryRef channel) {
        char name[160], subgroup[160];
        copyName(IOReportChannelGetChannelName(channel), name, sizeof name);
        copyName(IOReportChannelGetSubGroup(channel), subgroup, sizeof subgroup);
        int32_t format = IOReportChannelGetFormat(channel);
        if (format == 1 && strcmp(subgroup, "Energy Counters") == 0) {
            // Millijoules on this build, calibrated against the nanojoule
            // "Energy Model" group: the ratio is 1.015e6.
            double joules = (double)IOReportSimpleGetIntegerValue(channel, 0) * 1e-3;
            if (strcmp(name, "ANE") == 0) ane += joules;
            else if (strcmp(name, "GPU") == 0 || strcmp(name, "GPU SRAM") == 0) gpu += joules;
            else if (strcmp(name, "DRAM") == 0 || strcmp(name, "DCS") == 0) dram += joules;
            else if (strcmp(name, "PCPU") == 0 || strcmp(name, "ECPU") == 0) cpu += joules;
        } else if (format == 1 && strcmp(subgroup, "DRAM Bandwidth") == 0) {
            // Exact monotonic byte counters, F1 and F2, read and write.
            double value = (double)IOReportSimpleGetIntegerValue(channel, 0);
            if (strstr(name, "RD")) readBytes += value;
            else if (strstr(name, "WR")) writeBytes += value;
        } else if (format == 2 && strcmp(subgroup, "Bandwidth") == 0
                   && strncmp(name, "ANE", 3) == 0) {
            // Residency only, never a rate: these buckets clip at 30 GB/s.
            //
            // Bucket 0 is the idle bucket and is deliberately skipped. Summing
            // every bucket gives about 24,000 over a two-second window whether
            // the block ran or sat powered down, because the total is just the
            // sampler ticking — a number that looks like evidence and is not.
            // The buckets above 0 are residency in a *non-idle* bandwidth band,
            // and those really are zero when nothing ran.
            int32_t buckets = IOReportStateGetCount(channel);
            for (int32_t index = 1; index < buckets; index++) {
                aneEvents += IOReportStateGetResidency(channel, index);
            }
        }
        return 0;
    });

    sample.ane_joules = ane;
    sample.gpu_joules = gpu;
    sample.dram_joules = dram;
    sample.cpu_joules = cpu;
    sample.dram_read_bytes = readBytes;
    sample.dram_write_bytes = writeBytes;
    sample.ane_bandwidth_events = aneEvents;
    sample.available = 1;

    CFRelease(closing);
    CFRelease(delta);
    CFRelease(meter->opening);
    free(meter);
    return sample;
}
