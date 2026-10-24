public import BasaltCore

/// A value type holding only its capabilities: `Sendable` implicitly, safe to call from any number of tasks at once. `preferredThreadCount` of 1 means no internal parallelism, not a concurrency limit.
public struct ReferenceBackend: ComputeBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.neon.reference"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        .available(ReferenceBackend(calibration: calibration))
    }

    public init(calibration: CalibrationProfile = .unmeasured) {
        capabilities = BackendCapabilities(
            supportedKinds: Set(OperationKind.allCases),
            supportedActivationTypes: [.float32, .float16],
            supportedQuantisations: QuantisationScheme.ggufSchemes.union([
                .mlxAffine(bits: 4, groupSize: 64),
                .mlxAffine(bits: 4, groupSize: 32),
                .mlxAffine(bits: 8, groupSize: 64),
                .none(.bfloat16)
            ]),
            maxWorkingSetBytes: HardwareProbe.physicalMemoryBytes,
            maxAllocationBytes: HardwareProbe.physicalMemoryBytes,
            execution: .perCore(coreCount: HardwareProbe.performanceCoreCount),
            preferredThreadCount: 1,
            affinity: .balanced,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(provenance: "reference backend, never benchmarked"))
    }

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

        let inputValues = try Self.materialise(request.input)
        var weightRow = MutableTensor(dataType: .float32, shape: try TensorShape([inner]))
        var biasValues: [Float]?
        if let bias = request.bias { biasValues = try Self.materialise(bias) }

        for column in 0 ..< columnCount {
            let row = try request.weights.rows(column ..< (column + 1))
            try BlockDequantiser.dequantise(row, into: &weightRow)
            weightRow.withSpan(of: Float.self) { weights in
                output.withMutableSpan(of: Float.self) { destination in
                    inputValues.withUnsafeBufferPointer { inputs in
                        for index in 0 ..< rowCount {
                            var total: Float = 0
                            for element in 0 ..< inner {
                                total +=
                                    unsafe inputs[index * inner + element]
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

    static func materialise(_ view: TensorView) throws(EngineError) -> [Float] {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return try buffer.toFloat32Array()
    }

    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        try BlockDequantiser.dequantise(view, into: &output)
    }
}
