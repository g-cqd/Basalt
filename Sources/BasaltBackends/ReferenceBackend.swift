import BasaltCore

/// The correctness oracle: portable, obviously-right implementations of every
/// primitive, against which every fast backend is checked.
///
/// Written for legibility, not speed. Each kernel is the definition of the
/// operation transcribed into Swift — no blocking, no vectorisation by hand, no
/// clever loop order — because the moment this backend is optimised it stops
/// being independent evidence and starts being a second implementation with
/// the same bugs. The compiler emits NEON from it where it can, which is the
/// only vectorisation here anybody planned.
///
/// The measured consequence is deliberate: this backend is roughly two orders
/// of magnitude below the machine's ceiling, and its calibration entry says so,
/// so the dispatcher will pick it only when it is the sole candidate.
///
/// ### Concurrency
/// A value type holding only its capabilities, so it is `Sendable` implicitly
/// and safe to call from any number of tasks at once. It reports
/// ``BackendCapabilities/preferredThreadCount`` of 1 because it does no
/// internal parallelism, not because it cannot be called concurrently.
public struct ReferenceBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.neon.reference"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    /// Always available: it needs nothing but the standard library, which is
    /// the point of having it. Every other backend can be absent.
    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        .available(ReferenceBackend(calibration: calibration))
    }

    public init(calibration: CalibrationProfile = .appleM1) {
        capabilities = BackendCapabilities(
            supportedKinds: Set(OperationKind.allCases),
            supportedActivationTypes: [.float32, .float16],
            supportedQuantisations: QuantisationScheme.ggufSchemes.union([
                .mlxAffine(bits: 4, groupSize: 64),
                .mlxAffine(bits: 4, groupSize: 32),
                .mlxAffine(bits: 8, groupSize: 64),
                .none(.bfloat16),
            ]),
            // Bounded by the machine, not by a device: this backend reads the
            // same mapped pages the loader produced.
            maxWorkingSetBytes: HardwareProbe.physicalMemoryBytes,
            maxAllocationBytes: HardwareProbe.physicalMemoryBytes,
            execution: .perCore(coreCount: HardwareProbe.performanceCoreCount),
            preferredThreadCount: 1,
            affinity: .balanced,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(provenance: "reference backend, never benchmarked"))
    }

    // MARK: - Matrix multiplication

    /// `output = input · weightsᵀ (+ bias)`.
    ///
    /// One weight row is unpacked at a time into a reused buffer and then
    /// dotted against every input row. That order exists for two reasons: the
    /// weights are the large operand, so touching each row once is the only
    /// access pattern that does not re-read the model from memory `m` times;
    /// and unpacking a row at a time means a quantised 4096x4096 matrix needs
    /// 16 KiB of scratch rather than 64 MiB.
    ///
    /// - Precondition: `output` is `rows * columns` fp32 elements.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the
    ///   output is the wrong size, or whatever dequantisation throws.
    /// - Complexity: O(*m* · *n* · *k*) time, O(*k*) auxiliary space. No
    ///   allocation inside any loop.
    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let rowCount = shape.rows
        let columnCount = shape.columns
        let inner = shape.inner
        guard output.elementCount == rowCount * columnCount, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [rowCount * columnCount], actual: [output.elementCount])
        }
        guard rowCount > 0, columnCount > 0 else { return }

        // Both scratch buffers are allocated once, outside every loop.
        let inputValues = try Self.materialise(request.input)
        var weightRow = MutableTensor(dataType: .float32, shape: try TensorShape([inner]))
        // `Optional.map` cannot carry a typed throw, so the bias is unpacked
        // with a plain branch rather than widening the error type to `any
        // Error` for one optional.
        var biasValues: [Float]?
        if let bias = request.bias { biasValues = try Self.materialise(bias) }

        for column in 0..<columnCount {
            let row = try request.weights.rows(column..<(column + 1))
            try BlockDequantiser.dequantise(row, into: &weightRow)
            weightRow.withSpan(of: Float.self) { weights in
                output.withMutableSpan(of: Float.self) { destination in
                    inputValues.withUnsafeBufferPointer { inputs in
                        for index in 0..<rowCount {
                            var total: Float = 0
                            // Straight accumulation in fp32. Pairwise summation
                            // would be more accurate, and is exactly the kind of
                            // cleverness an oracle must not have: it would hide
                            // a real backend's accumulation error rather than
                            // exposing it.
                            for element in 0..<inner {
                                total += unsafe inputs[index * inner + element]
                                    * weights[element]
                            }
                            destination[index * columnCount + column] =
                                total + (biasValues?[column] ?? 0)
                        }
                    }
                }
            }
        }
    }

    /// Unpacks any tensor into a plain fp32 array.
    ///
    /// The oracle's one concession to memory: activations are small — a decode
    /// step's are one row — and materialising them removes a per-element switch
    /// on the element type from the innermost loop, where it would obscure the
    /// arithmetic being checked.
    ///
    /// - Complexity: O(*n*) time and space.
    static func materialise(_ view: TensorView) throws(EngineError) -> [Float] {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return try buffer.toFloat32Array()
    }

    /// Unpacks quantised weights into `output`'s element type.
    ///
    /// - Complexity: O(*n*).
    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        try BlockDequantiser.dequantise(view, into: &output)
    }
}
