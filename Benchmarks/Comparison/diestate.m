// Machine state at the moment a measurement is about to start.
//
// **Why this exists rather than parsing `pmset -g therm`.** On this machine
// (M1, build 26A5388g) `pmset -g therm` prints:
//
//     Note: No thermal warning level has been recorded
//     Note: No performance warning level has been recorded
//     Note: No CPU power status has been recorded
//
// -- i.e. it reports *nothing at all*, and has no `CPU_Speed_Limit` line to
// gate on. Gating only on that output would therefore pass unconditionally and
// look like a check while being none. The absence of a recorded limit is not
// evidence of an unthrottled die; it is evidence that nothing has written to
// that key.
//
// So this reports four independent signals, three declarative and one
// empirical, and the empirical one is the one that actually catches the failure
// mode that has already corrupted measurements here:
//
//   thermal_state   `NSProcessInfo.thermalState`, unentitled and documented.
//                   Coarse (four levels) and lags the die, but it is the only
//                   thermal signal Apple exposes without root.
//   low_power_mode  Caps clocks outright. A run taken with it on is not
//                   comparable to one taken with it off.
//   power_source    On battery the SoC runs to a different power target than on
//                   AC. Comparing across the two is comparing two machines.
//   probe_ns        A fixed amount of arithmetic, timed. This is the honest
//                   one. It does not ask the OS whether the die is throttled,
//                   it asks how fast the die actually is right now. If a
//                   background daemon or a thermal cap has halved the clock,
//                   this number roughly doubles, and it does so whether or not
//                   `pmset` ever admits it.
//
// `probe_ns` is calibrated by `--calibrate`, which takes the *minimum* over
// many repetitions -- the minimum, not the median, because the fastest observed
// time is the closest thing to the unthrottled speed of the machine and every
// perturbation can only make it slower.
//
// Build:
//   clang -O2 -o diestate diestate.m -framework Foundation -framework IOKit

#import <Foundation/Foundation.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_seconds(void) {
    static mach_timebase_info_data_t timebase;
    if (!timebase.denom) mach_timebase_info(&timebase);
    return (double)mach_absolute_time() * timebase.numer / timebase.denom * 1e-9;
}

// A fixed, un-vectorisable, un-foldable dependent chain. Serial by construction
// so it measures clock rather than issue width: each iteration needs the
// previous result. `volatile` on the sink stops the whole loop being deleted.
__attribute__((noinline)) static uint64_t probe_work(uint64_t iterations) {
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (uint64_t i = 0; i < iterations; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x += 0x9E3779B97F4A7C15ULL;
    }
    return x;
}

#define PROBE_ITERATIONS 8000000ULL

static double run_probe(void) {
    static volatile uint64_t sink;
    double start = now_seconds();
    uint64_t value = probe_work(PROBE_ITERATIONS);
    double elapsed = now_seconds() - start;
    sink = value;
    (void)sink;
    return elapsed;
}

static const char *thermal_state_name(NSProcessInfoThermalState state) {
    switch (state) {
        case NSProcessInfoThermalStateNominal: return "nominal";
        case NSProcessInfoThermalStateFair: return "fair";
        case NSProcessInfoThermalStateSerious: return "serious";
        case NSProcessInfoThermalStateCritical: return "critical";
    }
    return "unknown";
}

// `pmset -g ps` is the documented way to read the power source and needs no
// entitlement. IOPowerSources would avoid the fork but returns the same string.
static void read_power_source(char *buffer, size_t capacity) {
    snprintf(buffer, capacity, "unknown");
    FILE *pipe = popen("/usr/bin/pmset -g ps 2>/dev/null", "r");
    if (!pipe) return;
    char line[512];
    while (fgets(line, sizeof line, pipe)) {
        if (strstr(line, "AC Power")) {
            snprintf(buffer, capacity, "ac");
            break;
        }
        if (strstr(line, "Battery Power")) {
            snprintf(buffer, capacity, "battery");
            break;
        }
    }
    pclose(pipe);
}

// Everything `pmset -g therm` had to say, verbatim-ish, so the record shows
// what was asked as well as what came back.
static void read_pmset_therm(char *buffer, size_t capacity) {
    snprintf(buffer, capacity, "unavailable");
    FILE *pipe = popen("/usr/bin/pmset -g therm 2>/dev/null", "r");
    if (!pipe) return;
    char line[512];
    long speed_limit = -1;
    int saw_no_status = 0;
    while (fgets(line, sizeof line, pipe)) {
        char *found = strstr(line, "CPU_Speed_Limit");
        if (found) {
            char *equals = strchr(found, '=');
            if (equals) speed_limit = strtol(equals + 1, NULL, 10);
        }
        if (strstr(line, "No CPU power status has been recorded")) saw_no_status = 1;
    }
    pclose(pipe);
    if (speed_limit >= 0) snprintf(buffer, capacity, "%ld", speed_limit);
    else if (saw_no_status) snprintf(buffer, capacity, "not_recorded");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        int calibrate = 0;
        int repetitions = 25;
        double reference_ns = 0;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--calibrate") == 0) {
                calibrate = 1;
            } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
                repetitions = atoi(argv[++i]);
            } else if (strcmp(argv[i], "--reference-ns") == 0 && i + 1 < argc) {
                reference_ns = atof(argv[++i]);
            } else {
                fprintf(stderr,
                        "usage: diestate [--calibrate [--reps N]] [--reference-ns NS]\n");
                return 2;
            }
        }

        // Warm the loop into i-cache and let the scheduler settle on a core
        // before anything is recorded.
        run_probe();

        double best = 1e30;
        int passes = calibrate ? repetitions : 3;
        for (int i = 0; i < passes; i++) {
            double elapsed = run_probe();
            if (elapsed < best) best = elapsed;
        }
        double probe_ns = best * 1e9;

        double load[3] = {0, 0, 0};
        getloadavg(load, 3);

        NSProcessInfo *info = NSProcessInfo.processInfo;
        char power_source[64];
        read_power_source(power_source, sizeof power_source);
        char therm[64];
        read_pmset_therm(therm, sizeof therm);

        double ratio = reference_ns > 0 ? probe_ns / reference_ns : 0;

        printf("{\"thermal_state\":\"%s\",\"low_power_mode\":%s,\"power_source\":\"%s\","
               "\"cpu_speed_limit\":\"%s\",\"load_1\":%.3f,\"load_5\":%.3f,\"load_15\":%.3f,"
               "\"probe_ns\":%.0f,\"probe_iterations\":%llu,\"probe_reference_ns\":%.0f,"
               "\"probe_ratio\":%.4f,\"active_processors\":%lu,\"physical_memory\":%llu}\n",
               thermal_state_name(info.thermalState),
               info.lowPowerModeEnabled ? "true" : "false", power_source, therm, load[0],
               load[1], load[2], probe_ns, (unsigned long long)PROBE_ITERATIONS, reference_ns,
               ratio, (unsigned long)info.activeProcessorCount,
               (unsigned long long)info.physicalMemory);
        return 0;
    }
}
