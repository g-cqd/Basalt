/// What a backend actually achieved when it was measured, and the roofline the
/// dispatcher prices operations with.
///
/// The engine chooses backends on evidence, and this is the evidence. Three
/// numbers per backend are enough because the model is a roofline: an operation
/// takes a fixed submission cost, plus the greater of the time to do its
/// arithmetic and the time to move its bytes.
///
/// That model is not an approximation chosen for convenience — it is what the
/// measurements show. A decode GEMV runs at 54-59 GB/s, which is 96-104% of the
/// GPU's peak read, at an arithmetic intensity near 0.5 against ridge points of
/// 24-92: firmly on the memory roof, and unimprovable by any compute unit. A
/// prefill GEMM at the same precision spans 259 to 5189 GFLOP/s across APIs:
/// firmly on the compute roof, where the API choice is everything. One formula
/// reproduces both, and reproduces the crossover between them without anyone
/// naming a threshold.
public struct PerformanceProfile: Sendable, Equatable, Codable {
    /// Sustained arithmetic rate per precision, in GFLOP/s, counting a
    /// multiply-accumulate as two FLOPs — the same accounting the probes used,
    /// so numbers transfer directly.
    public var throughputGFLOPS: [TensorDataType: Double]

    /// Sustained streaming read rate in GB/s (10^9 bytes, not GiB).
    ///
    /// Measured against the weight bytes only, which is what a GEMV moves.
    public var achievedBandwidthGBs: Double

    /// Fixed cost of getting one operation onto this backend, in seconds.
    ///
    /// This is the field that makes small operations land on the CPU. A 512
    /// shaped matmul measured 0.33 ms on the CPU against 0.44 ms on the ANE
    /// even though the ANE's arithmetic rate is higher, because submission
    /// dominates at that size. Recording the overhead rather than a size
    /// threshold means the crossover moves correctly when the shape, the
    /// precision, or the quantisation changes.
    public var submissionOverheadSeconds: Double

    /// Where these numbers came from: machine, OS build, probe, date.
    ///
    /// Required rather than optional. A performance number with no provenance
    /// gets copied forward past the hardware it describes, and then the
    /// dispatcher is choosing on fiction.
    public var provenance: String

    public init(
        throughputGFLOPS: [TensorDataType: Double],
        achievedBandwidthGBs: Double,
        submissionOverheadSeconds: Double,
        provenance: String
    ) {
        self.throughputGFLOPS = throughputGFLOPS
        self.achievedBandwidthGBs = achievedBandwidthGBs
        self.submissionOverheadSeconds = submissionOverheadSeconds
        self.provenance = provenance
    }

    /// The arithmetic rate to price `operation` at.
    ///
    /// Looked up by the activation type first, since that is the precision the
    /// multiplies actually run in, then by the accumulator type, then by the
    /// slowest rate on file. The last fallback is deliberately pessimistic: a
    /// backend that never measured the precision being asked for should lose a
    /// tie, not win one.
    func rateGFLOPS(for operation: OperationDescriptor) -> Double? {
        if let rate = throughputGFLOPS[operation.activationType] { return rate }
        if let rate = throughputGFLOPS[operation.accumulatorType] { return rate }
        return throughputGFLOPS.values.min()
    }

    /// Predicted wall time for `operation`, in seconds.
    ///
    /// - Returns: `nil` when no rate has ever been measured for this backend,
    ///   which is how an uncalibrated backend declines to be chosen on a
    ///   performance argument rather than being chosen on a made-up one.
    public func estimatedSeconds(for operation: OperationDescriptor) -> Double? {
        guard let rate = rateGFLOPS(for: operation), rate > 0, achievedBandwidthGBs > 0 else {
            return nil
        }
        let computeSeconds = Double(operation.flopCount) / (rate * 1e9)
        let memorySeconds = Double(operation.trafficByteCount) / (achievedBandwidthGBs * 1e9)
        return submissionOverheadSeconds + Swift.max(computeSeconds, memorySeconds)
    }

    /// Arithmetic intensity at which this backend stops being memory-bound, in
    /// FLOPs per byte.
    ///
    /// The roofline's ridge point. Measured ridge points on this machine run
    /// from 24 to 92 depending on the unit, which is why a GEMV at ~0.5 cannot
    /// be rescued by moving it to a faster one.
    public func ridgePoint(for type: TensorDataType) -> Double? {
        guard let rate = throughputGFLOPS[type], achievedBandwidthGBs > 0 else { return nil }
        return rate / achievedBandwidthGBs
    }

    /// A profile that admits it has never been measured.
    ///
    /// Used by a backend that is present but unbenchmarked, and by the SME stub
    /// on hardware that has no SME at all.
    public static func unmeasured(provenance: String) -> PerformanceProfile {
        PerformanceProfile(
            throughputGFLOPS: [:], achievedBandwidthGBs: 0,
            submissionOverheadSeconds: 0, provenance: provenance)
    }
}
