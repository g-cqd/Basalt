public struct PerformanceProfile: Sendable, Equatable, Codable {
    /// Counts a multiply-accumulate as two FLOPs — the same accounting the probes used, so numbers transfer directly.
    public var throughputGFLOPS: [TensorDataType: Double]

    /// GB/s means 10^9 bytes, not GiB — measured against weight bytes only, which is what a GEMV moves.
    public var achievedBandwidthGBs: Double

    /// Recording overhead (not a size threshold) means the CPU-vs-accelerator crossover moves correctly when shape, precision, or quantisation changes.
    public var submissionOverheadSeconds: Double

    /// Required, not optional — a performance number with no provenance gets copied forward past the hardware it describes, and the dispatcher ends up choosing on fiction.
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

    /// Falls back to the slowest rate on file when the precision was never measured — deliberately pessimistic, so an uncalibrated backend loses a tie rather than winning one.
    func rateGFLOPS(for operation: OperationDescriptor) -> Double? {
        if let rate = throughputGFLOPS[operation.activationType] { return rate }
        if let rate = throughputGFLOPS[operation.accumulatorType] { return rate }
        return throughputGFLOPS.values.min()
    }

    /// `nil` when no rate has ever been measured, so an uncalibrated backend declines to be chosen rather than being chosen on a made-up number.
    public func estimatedSeconds(for operation: OperationDescriptor) -> Double? {
        guard let rate = rateGFLOPS(for: operation), rate > 0, achievedBandwidthGBs > 0 else {
            return nil
        }
        let computeSeconds = Double(operation.flopCount) / (rate * 1e9)
        let memorySeconds = Double(operation.trafficByteCount) / (achievedBandwidthGBs * 1e9)
        return submissionOverheadSeconds + Swift.max(computeSeconds, memorySeconds)
    }

    /// The roofline's ridge point — measured 24-92 depending on unit, which is why a GEMV at arithmetic intensity ~0.5 can't be rescued by a faster backend.
    public func ridgePoint(for type: TensorDataType) -> Double? {
        guard let rate = throughputGFLOPS[type], achievedBandwidthGBs > 0 else { return nil }
        return rate / achievedBandwidthGBs
    }

    public static func unmeasured(provenance: String) -> PerformanceProfile {
        PerformanceProfile(
            throughputGFLOPS: [:], achievedBandwidthGBs: 0,
            submissionOverheadSeconds: 0, provenance: provenance)
    }
}
