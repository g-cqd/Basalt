#ifndef CBASALT_METER_H
#define CBASALT_METER_H

#include <stdint.h>

typedef struct BasaltMeter BasaltMeter;

typedef struct {
    double seconds;

    double ane_joules;
    double gpu_joules;
    double dram_joules;
    double cpu_joules;

    double dram_read_bytes;
    double dram_write_bytes;

    /// Count of sample intervals where the ANE was in a non-idle bandwidth bucket (idle excluded) — positive evidence the ANE did work.
    uint64_t ane_bandwidth_events;

    /// 0 means every field above is zero because sampling failed, not because nothing happened.
    int32_t available;
} BasaltMeterSample;

/// Returns NULL when the counters are unavailable — callers should report that, not treat it as zero energy.
BasaltMeter *basalt_meter_start(void);

BasaltMeterSample basalt_meter_stop(BasaltMeter *meter);

double basalt_meter_now(void);

#endif  // CBASALT_METER_H
