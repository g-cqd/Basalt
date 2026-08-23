// Per-block energy and exact DRAM traffic, from IOReport's "PMP" group.
//
// **Why this exists rather than a GPU timer.** The obvious way to time work on
// an Apple accelerator is `MTLCommandBuffer`'s `GPUStartTime`/`GPUEndTime`, and
// on any path where placement may be the neural engine those two numbers are
// worse than useless: they time an *empty command buffer* and report a rate
// about 74,000x too fast. Nothing about the API says so. Wall clock plus
// output verification is the only honest timing, and this header supplies the
// other half — what the work actually cost.
//
// Three instruments, all readable unentitled on build 26A5388g:
//
//   "PMP" / "Energy Counters"  Format 1, per-block energy in MILLIJOULES.
//                              Channels include ANE, GPU, GPU SRAM, DRAM, DCS,
//                              PCPU, ECPU. Calibrated against "Energy Model" /
//                              "GPU Energy", which is in nanojoules: the ratio
//                              is 1.015e6, i.e. these really are mJ.
//   "PMP" / "DRAM Bandwidth"   Format 1, channels F1/F2 RD/WR. EXACT monotonic
//                              byte counters for the two DRAM channel groups.
//                              Not histograms, not clipped -- the quantitative
//                              instrument.
//   "PMP" / "Bandwidth"        Format 2, a residency histogram whose buckets are
//                              bandwidth labels. Deliberately NOT used for
//                              numbers: ANE RD/WR clip at 30 GB/s. Residency in
//                              the buckets ABOVE the idle one answers "did this
//                              block move any data", which is how you prove
//                              placement without trusting anyone's API. Summing
//                              every bucket instead answers nothing: the total
//                              is the sampler's own tick rate and is the same
//                              whether the block ran or was powered down.
//
// Everything here is read-only sampling. No entitlement, no root, no SIP change.

#ifndef CBASALT_METER_H
#define CBASALT_METER_H

#include <stdint.h>

/// An open subscription to the counters.
typedef struct BasaltMeter BasaltMeter;

/// One measurement window.
typedef struct {
    /// Wall clock, from `mach_absolute_time`. The only trustworthy clock here.
    double seconds;

    /// Energy per block, in joules.
    double ane_joules;
    double gpu_joules;
    double dram_joules;
    double cpu_joules;

    /// Exact DRAM bytes moved, summed over both channel groups.
    double dram_read_bytes;
    double dram_write_bytes;

    /// Sample intervals the neural engine spent in a *non-idle* bandwidth
    /// bucket.
    ///
    /// Positive evidence that this silicon did the work, independent of
    /// anything the framework under test claims about placement. Measured with
    /// MPSGraph, which is documented nowhere as using the neural engine: an
    /// fp16 block raises the ANE energy counter from 1.7 J idle to 7.9 J while
    /// GPU energy does not move at all.
    ///
    /// The idle bucket is excluded. Including it yields about 24,000 over a
    /// two-second window whether the block ran or was powered down, because the
    /// total is then just the sampler ticking.
    uint64_t ane_bandwidth_events;

    /// Whether the counters could be read. 0 means every field above is zero
    /// because sampling failed, not because nothing happened.
    int32_t available;
} BasaltMeterSample;

/// Opens a subscription and takes the opening sample.
///
/// - Returns: NULL when the counters are unavailable, which a caller reports
///   rather than treats as zero energy.
BasaltMeter *basalt_meter_start(void);

/// Takes the closing sample, computes the delta, and frees the meter.
BasaltMeterSample basalt_meter_stop(BasaltMeter *meter);

/// Monotonic wall clock in seconds.
double basalt_meter_now(void);

#endif  // CBASALT_METER_H
