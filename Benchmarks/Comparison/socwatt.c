// Whole-SoC energy and DRAM traffic around an arbitrary subprocess.
//
// **Why this is a separate binary rather than a call inside the engine.**
// `Sources/CBasaltMeter` subscribes to IOReport's "PMP" group with
// `IOReportCopyChannelsInGroup(CFSTR("PMP"), NULL, ...)`. That subscription has
// no process filter and cannot have one: the counters are in the power manager,
// which knows about silicon blocks and not about tasks. So the number it
// produces is *whole-SoC energy over a wall-clock window*, not the energy the
// calling process used — which is exactly what `EnergyMeasurement.totalJoules`
// already says in its own doc comment ("Energy attributable to the whole SoC
// over the window").
//
// That has a consequence for a cross-engine comparison, and it runs the
// opposite way to the obvious assumption. It is *not* true that Basalt can be
// metered precisely and a competitor only crudely. Neither can be metered
// per-process. Both can be metered whole-SoC. The only honest arrangement is
// therefore to point the *same* instrument at both, from outside, which is what
// this program is for: it starts the counters, runs a child to completion, and
// reports the delta. Measuring Basalt from inside its own process and
// llama.cpp from outside would compare two different quantities and quietly
// favour whichever one excluded more of its own overhead.
//
// Two further consequences the reader has to be told about, because they are
// large and they do not cancel:
//
//   1. Idle draw is included. An M1 at rest still burns roughly 0.4-1.5 W
//      through these counters. Over a short run that is a big fraction of the
//      total, and it inflates the *slower* engine more, because the slower
//      engine holds the window open longer. Subtract a measured idle baseline
//      (`--idle`) before quoting joules per token, and quote both numbers.
//   2. Anything else on the machine is included. This is the same reason the
//      harness refuses to run on a loaded machine. Energy is *more* sensitive
//      to a noisy neighbour than time is, not less: a competing compile adds
//      its watts directly to the total.
//
// Process startup and model load are inside the window too. That penalises a
// cold `mmap` and rewards a warm page cache, so the harness reports the cold
// run separately rather than folding it in.
//
// Read-only sampling: no entitlement, no root, no SIP change.
//
// Build:
//   clang -O2 -o socwatt socwatt.c -framework CoreFoundation -framework IOKit -lIOReport

#include <CoreFoundation/CoreFoundation.h>
#include <errno.h>
#include <mach/mach_time.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// IOReport's C interface is exported by libIOReport.dylib and declared in no
// SDK header, so the entry points used here are declared by hand. Identical to
// the declarations in Sources/CBasaltMeter/CBasaltMeter.c on purpose: the two
// must read the same channels the same way or the comparison is meaningless.
typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t,
                                                          uint64_t, uint64_t);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef,
                                                          CFMutableDictionaryRef *, uint64_t,
                                                          CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef,
                                             CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern void IOReportIterate(CFDictionaryRef, int (^)(CFDictionaryRef));
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef);
extern int32_t IOReportChannelGetFormat(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern uint64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);

static double now_seconds(void) {
    static mach_timebase_info_data_t timebase;
    if (!timebase.denom) mach_timebase_info(&timebase);
    return (double)mach_absolute_time() * timebase.numer / timebase.denom * 1e-9;
}

static void copy_name(CFStringRef string, char *buffer, size_t capacity) {
    if (!string || !CFStringGetCString(string, buffer, capacity, kCFStringEncodingUTF8)) {
        buffer[0] = '\0';
    }
}

typedef struct {
    double seconds;
    double ane_joules, gpu_joules, dram_joules, cpu_joules;
    double dram_read_bytes, dram_write_bytes;
    uint64_t ane_bandwidth_events;
    int available;
} Sample;

typedef struct {
    IOReportSubscriptionRef subscription;
    CFMutableDictionaryRef channels;
    CFDictionaryRef opening;
    double started_at;
} Meter;

static Meter *meter_start(void) {
    CFMutableDictionaryRef channels = IOReportCopyChannelsInGroup(CFSTR("PMP"), NULL, 0, 0, 0);
    if (!channels) return NULL;
    CFMutableDictionaryRef subscribed = NULL;
    IOReportSubscriptionRef subscription =
        IOReportCreateSubscription(NULL, channels, &subscribed, 0, NULL);
    if (!subscription) {
        CFRelease(channels);
        return NULL;
    }
    Meter *meter = calloc(1, sizeof *meter);
    meter->subscription = subscription;
    meter->channels = subscribed ? subscribed : channels;
    meter->opening = IOReportCreateSamples(meter->subscription, meter->channels, NULL);
    meter->started_at = now_seconds();
    return meter;
}

static Sample meter_stop(Meter *meter) {
    Sample sample;
    memset(&sample, 0, sizeof sample);
    if (!meter) return sample;
    sample.seconds = now_seconds() - meter->started_at;
    if (!meter->opening) {
        free(meter);
        return sample;
    }
    CFDictionaryRef closing = IOReportCreateSamples(meter->subscription, meter->channels, NULL);
    CFDictionaryRef delta = IOReportCreateSamplesDelta(meter->opening, closing, NULL);

    __block double ane = 0, gpu = 0, dram = 0, cpu = 0;
    __block double read_bytes = 0, write_bytes = 0;
    __block uint64_t ane_events = 0;
    IOReportIterate(delta, ^int(CFDictionaryRef channel) {
      char name[160], subgroup[160];
      copy_name(IOReportChannelGetChannelName(channel), name, sizeof name);
      copy_name(IOReportChannelGetSubGroup(channel), subgroup, sizeof subgroup);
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
          double value = (double)IOReportSimpleGetIntegerValue(channel, 0);
          if (strstr(name, "RD")) read_bytes += value;
          else if (strstr(name, "WR")) write_bytes += value;
      } else if (format == 2 && strcmp(subgroup, "Bandwidth") == 0
                 && strncmp(name, "ANE", 3) == 0) {
          // Residency only, never a rate: these buckets clip at 30 GB/s.
          // Bucket 0 is idle and is skipped -- summing it in makes a
          // powered-down block look busy, because the total is then just the
          // sampler's own tick rate.
          int32_t buckets = IOReportStateGetCount(channel);
          for (int32_t index = 1; index < buckets; index++) {
              ane_events += IOReportStateGetResidency(channel, index);
          }
      }
      return 0;
    });

    sample.ane_joules = ane;
    sample.gpu_joules = gpu;
    sample.dram_joules = dram;
    sample.cpu_joules = cpu;
    sample.dram_read_bytes = read_bytes;
    sample.dram_write_bytes = write_bytes;
    sample.ane_bandwidth_events = ane_events;
    sample.available = 1;

    CFRelease(closing);
    CFRelease(delta);
    CFRelease(meter->opening);
    free(meter);
    return sample;
}

static void emit(FILE *out, const Sample *s, int exit_status) {
    double total = s->ane_joules + s->gpu_joules + s->dram_joules + s->cpu_joules;
    fprintf(out,
            "{\"available\":%s,\"seconds\":%.9f,\"exit_status\":%d,"
            "\"ane_joules\":%.6f,\"gpu_joules\":%.6f,\"dram_joules\":%.6f,"
            "\"cpu_joules\":%.6f,\"total_joules\":%.6f,"
            "\"dram_read_bytes\":%.0f,\"dram_write_bytes\":%.0f,"
            "\"ane_bandwidth_events\":%llu,\"scope\":\"whole-soc\"}\n",
            s->available ? "true" : "false", s->seconds, exit_status, s->ane_joules,
            s->gpu_joules, s->dram_joules, s->cpu_joules, total, s->dram_read_bytes,
            s->dram_write_bytes, (unsigned long long)s->ane_bandwidth_events);
}

static int usage(void) {
    fprintf(stderr,
            "usage: socwatt [-o out.json] --idle SECONDS\n"
            "       socwatt [-o out.json] -- COMMAND [ARGS...]\n"
            "\n"
            "Reports whole-SoC energy over the window. Not per-process: these\n"
            "counters are in the power manager and cannot be attributed to a\n"
            "task. Subtract an --idle baseline before quoting joules per token.\n");
    return 2;
}

int main(int argc, char **argv) {
    const char *out_path = NULL;
    double idle_seconds = 0;
    int i = 1;

    for (; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--idle") == 0 && i + 1 < argc) {
            idle_seconds = atof(argv[++i]);
        } else if (strcmp(argv[i], "--") == 0) {
            i++;
            break;
        } else if (argv[i][0] == '-') {
            return usage();
        } else {
            break;
        }
    }

    FILE *out = stdout;
    if (out_path) {
        out = fopen(out_path, "w");
        if (!out) {
            fprintf(stderr, "socwatt: cannot open %s: %s\n", out_path, strerror(errno));
            return 1;
        }
    }

    Meter *meter = meter_start();
    if (!meter) {
        // Reported, never treated as zero energy.
        Sample empty;
        memset(&empty, 0, sizeof empty);
        emit(out, &empty, -1);
        if (out_path) fclose(out);
        fprintf(stderr, "socwatt: IOReport counters unavailable\n");
        return 1;
    }

    int exit_status = 0;
    if (idle_seconds > 0) {
        usleep((useconds_t)(idle_seconds * 1e6));
    } else {
        if (i >= argc) {
            meter_stop(meter);
            if (out_path) fclose(out);
            return usage();
        }
        pid_t pid;
        int rc = posix_spawnp(&pid, argv[i], NULL, NULL, &argv[i], environ);
        if (rc != 0) {
            meter_stop(meter);
            fprintf(stderr, "socwatt: cannot spawn %s: %s\n", argv[i], strerror(rc));
            if (out_path) fclose(out);
            return 1;
        }
        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) continue;
        exit_status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }

    Sample sample = meter_stop(meter);
    emit(out, &sample, exit_status);
    if (out_path) fclose(out);
    return exit_status;
}
