public import BasaltCore

import class Foundation.Thread

/// Exists because residency (weights compiled in, not streamed) measures 9534 GFLOP/s here vs 5115 for the general graph API, 2287 GPU-only, 1163 fp32 matrix coprocessor.
public struct ANEGraphBackend: GraphBackend, ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = ANEGraphBackendIdentifier

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities

    public var supportedOperations: Set<GraphOperation> {
        ANEGraphConstraints.supportedOperations
    }

    /// 512 MiB, with margin below a measured cliff: 352 chained 1x1 convolutions compile at 704 MiB, 384 kill the compiler's helper process at 768 MiB.
    public let maximumCompiledConstantBytes = 512 << 20

    private init(capabilities: BackendCapabilities) {
        self.capabilities = capabilities
    }

    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard case .available = ANERuntime.availability else {
            let reason = ANERuntime.availability.reason ?? "unavailable"
            return .unavailable(reason: "\(reason); compiled regions are not usable here")
        }
        var performance =
            calibration[backendIdentifier]
            ?? .unmeasured(provenance: "no compiled-region sweep on file for this machine")
        if let warning = ANERuntime.buildWarning {
            performance.provenance += "; \(warning)"
        }
        return .available(
            ANEGraphBackend(
                capabilities: BackendCapabilities(
                    supportedKinds: [],
                    supportedActivationTypes: [ANEGraphConstraints.boundaryDataType, .float32],
                    supportedQuantisations: [.none(.float16), .none(.float32), .q8_0, .none(.int8)],
                    maxWorkingSetBytes: 512 << 20,
                    maxAllocationBytes: 512 << 20,
                    execution: .perDevice,
                    preferredThreadCount: 1,
                    affinity: .computeBound,
                    performance: performance,
                    participation: [.compiledSubgraph])))
    }

    /// Compile is a blocking call into a system daemon (hundreds of ms), so it runs on a dedicated thread rather than the cooperative pool, which it would otherwise starve.
    public func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph {
        let coveredNodes = 0 ..< graph.nodes.count
        let overhead = ANEGraphConstraints.dispatchOverheadSeconds
        // Architecture-gated native NEON HWX fast path (M2 `h14g`/`h14s` and M3 `h15g` only):
        // compiles eligible single-projection or fused-activation graphs directly in NEON SIMD
        // without MIL emission or Apple's `ANECCompile` service.
        if ANEHWXCache.isSupportedOnHost {
            try graph.validate()
            if let nativeGraph = ANENativeCompiler.tryCompileNativeDense(
                graph: graph, backend: Self.backendIdentifier,
                coveredNodes: coveredNodes, dispatchOverheadSeconds: overhead)
            {
                return nativeGraph
            }
        }
        let program = try MILLowering.lower(graph)
        guard program.constantByteCount <= maximumCompiledConstantBytes else {
            throw refusal(
                "region \(graph.name) compiles in \(program.constantByteCount) bytes of "
                    + "constants, over the \(maximumCompiledConstantBytes) this backend accepts")
        }
        let outcome: Result<ANECompiledGraph, EngineError> = await withCheckedContinuation {
            continuation in
            let thread = Thread {
                do throws(EngineError) {
                    continuation.resume(
                        returning: .success(
                            try ANECompiledGraph(
                                program: program, backend: Self.backendIdentifier,
                                coveredNodes: coveredNodes, dispatchOverheadSeconds: overhead)))
                } catch {
                    continuation.resume(returning: .failure(error))
                }
            }
            thread.name = "basalt.ane.compile"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return try outcome.get()
    }

    private func regionOnly(_ what: String) -> EngineError {
        .unsupportedOperation(
            backend: Self.backendIdentifier.rawValue,
            operation: "\(what): this backend runs compiled regions only, because one primitive "
                + "costs the same \(ANEGraphConstraints.dispatchOverheadSeconds) s dispatch as a "
                + "whole block")
    }

    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly(request.descriptor.description) }

    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) { throw regionOnly("dequantise \(view.quantisation)") }
}
