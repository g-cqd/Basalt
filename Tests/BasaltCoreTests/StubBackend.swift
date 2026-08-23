import BasaltCore

/// A backend that does no arithmetic, exists only to be dispatched to, and
/// records what it was asked for.
///
/// The dispatcher's behaviour is entirely a function of what backends *declare*,
/// so testing it needs declarations, not kernels. Building the test double
/// against the real protocol also keeps the protocol honest: anything awkward
/// to stub here is awkward for a real backend to implement.
struct StubBackend: ComputeBackend {
    let identifier: BackendIdentifier
    let capabilities: BackendCapabilities

    init(
        identifier: BackendIdentifier,
        kinds: Set<OperationKind> = Set(OperationKind.allCases),
        activationTypes: Set<TensorDataType> = [.float32, .float16],
        quantisations: Set<QuantisationScheme> = QuantisationScheme.ggufSchemes,
        maxWorkingSetBytes: Int = 13_958_643_712,
        maxAllocationBytes: Int = 9_544_663_072,
        execution: ExecutionDomain = .perCore(coreCount: 4),
        preferredThreadCount: Int = 4,
        affinity: WorkloadAffinity = .balanced,
        performance: PerformanceProfile
    ) {
        self.identifier = identifier
        self.capabilities = BackendCapabilities(
            supportedKinds: kinds,
            supportedActivationTypes: activationTypes,
            supportedQuantisations: quantisations,
            maxWorkingSetBytes: maxWorkingSetBytes,
            maxAllocationBytes: maxAllocationBytes,
            execution: execution,
            preferredThreadCount: preferredThreadCount,
            affinity: affinity,
            performance: performance)
    }

    private func refuse(_ what: String) -> EngineError {
        .unsupportedOperation(backend: identifier.rawValue, operation: what)
    }

    func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("gemm") }

    func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("rmsNorm") }

    func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("softmax") }

    func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("rope") }

    func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("activation") }

    func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) { throw refuse("dequantise") }
}

extension PerformanceProfile {
    /// A profile with one precision measured, for tests that only care about
    /// the ordering the numbers produce.
    static func measured(
        gflops: Double, bandwidthGBs: Double, overheadSeconds: Double = 0,
        type: TensorDataType = .float16
    ) -> PerformanceProfile {
        PerformanceProfile(
            throughputGFLOPS: [type: gflops], achievedBandwidthGBs: bandwidthGBs,
            submissionOverheadSeconds: overheadSeconds, provenance: "test fixture")
    }
}
