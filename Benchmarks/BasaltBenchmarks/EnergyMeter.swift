import CBasaltMeter
import Foundation

/// What a measured window cost, in time, energy and DRAM traffic.
///
/// **Wall clock only, deliberately.** The usual way to time accelerator work is
/// `MTLCommandBuffer`'s `GPUStartTime`/`GPUEndTime`, and on any path where the
/// work may land on the neural engine those two numbers time an empty command
/// buffer and report a rate roughly 74,000x too fast. Nothing in the API says
/// so, and the number is plausible enough to publish. Every figure this type
/// produces comes from `mach_absolute_time` around verified output.
struct EnergyMeasurement {
    let seconds: Double
    let aneJoules: Double
    let gpuJoules: Double
    let dramJoules: Double
    let cpuJoules: Double
    let dramReadBytes: Double
    let dramWriteBytes: Double

    /// Events on the accelerator's bandwidth channel.
    ///
    /// A power-gated block emits none, so a non-zero count is evidence that
    /// this silicon ran — independent of anything the framework under test
    /// claims about placement.
    let aneBandwidthEvents: UInt64

    /// Whether the counters could be read at all.
    let isAvailable: Bool

    /// Energy attributable to the whole SoC over the window.
    var totalJoules: Double { aneJoules + gpuJoules + dramJoules + cpuJoules }

    /// Billions of floating-point operations per second, given the operation
    /// count the caller knows.
    func gigaFLOPSPerSecond(flops: Double) -> Double {
        seconds > 0 ? flops / seconds * 1e-9 : 0
    }

    /// Billions of floating-point operations per joule.
    ///
    /// Charged against the accelerator's own block plus DRAM, which is what the
    /// work actually consumes: the CPU figure over the same window is dominated
    /// by the thread spinning the dispatch loop and would flatter or penalise a
    /// backend according to how busy its host loop is.
    func gigaFLOPSPerJoule(flops: Double, blockJoules: Double) -> Double {
        let energy = blockJoules + dramJoules
        return energy > 0 ? flops / energy * 1e-9 : 0
    }
}

/// Samples IOReport's per-block energy and exact DRAM byte counters around a
/// measured window.
struct EnergyMeter {
    /// Runs `body` with the counters open and reports what it cost.
    ///
    /// - Returns: a measurement whose `isAvailable` is false when the counters
    ///   could not be read, so a caller reports "not measured" rather than
    ///   "zero joules".
    static func measure<Result>(_ body: () throws -> Result) rethrows -> (
        result: Result, measurement: EnergyMeasurement
    ) {
        let meter = basalt_meter_start()
        let started = basalt_meter_now()
        let result = try body()
        guard let meter else {
            return (
                result,
                EnergyMeasurement(
                    seconds: basalt_meter_now() - started, aneJoules: 0, gpuJoules: 0,
                    dramJoules: 0, cpuJoules: 0, dramReadBytes: 0, dramWriteBytes: 0,
                    aneBandwidthEvents: 0, isAvailable: false)
            )
        }
        let sample = basalt_meter_stop(meter)
        return (
            result,
            EnergyMeasurement(
                seconds: sample.seconds, aneJoules: sample.ane_joules,
                gpuJoules: sample.gpu_joules, dramJoules: sample.dram_joules,
                cpuJoules: sample.cpu_joules, dramReadBytes: sample.dram_read_bytes,
                dramWriteBytes: sample.dram_write_bytes,
                aneBandwidthEvents: sample.ane_bandwidth_events,
                isAvailable: sample.available != 0)
        )
    }
}
