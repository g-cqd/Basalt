import AemiKernel
public import BasaltCore
import Foundation
public import Metal

/// Channel-split GPU + Apple Neural Engine FFN prefill executor with chip-aware M1–M6 roofline
/// sizing, `S >= 4` decode-width padding (avoiding fatal M5 / macOS 27 IOKit `0xe00002c2`), and
/// inverted-polarity 3-flight `ANEWatchdogHandoff` fail-open protection.
public final class ChannelSplitANEFFN: Sendable {
    /// Apple Silicon SKU tier used by the M1–M6 roofline split heuristic.
    public enum SiliconTier: String, Sendable, Equatable, CaseIterable {
        case base
        case pro
        case max
        case ultra
    }

    public struct SplitGeometry: Sendable, Equatable {
        public let layerIndex: Int
        public let width: Int
        public let totalIntermediate: Int
        public let gpuChannels: Int
        public let aneChannels: Int
        public let tokens: Int
        /// Physical ANE spatial width (`>= 4` and multiple of `4`), guarding M5 / macOS 27 `0xe00002c2`.
        public let paddedANETokens: Int
    }

    public let geometry: SplitGeometry
    public let aneCompiled: ANECompiledGraph
    public let handoff: ANEWatchdogHandoff
    private let gpuGate: TensorView
    private let gpuUp: TensorView
    private let gpuDown: TensorView
    private let normGain: TensorView?
    private let normEpsilon: Float
    private let activation: ActivationFunction

    private init(
        geometry: SplitGeometry,
        aneCompiled: ANECompiledGraph,
        handoff: ANEWatchdogHandoff,
        gpuGate: TensorView,
        gpuUp: TensorView,
        gpuDown: TensorView,
        normGain: TensorView?,
        normEpsilon: Float,
        activation: ActivationFunction
    ) {
        self.geometry = geometry
        self.aneCompiled = aneCompiled
        self.handoff = handoff
        self.gpuGate = gpuGate
        self.gpuUp = gpuUp
        self.gpuDown = gpuDown
        self.normGain = normGain
        self.normEpsilon = normEpsilon
        self.activation = activation
    }

    /// Compiles a channel-split FFN stage for `layer`. When `aneShare` is `nil`, selects the live
    /// host's M1–M6 roofline share via `hostRooflineShare(device:sequenceLength:)`.
    public static func compile(
        layer index: Int,
        weights: ModelWeights,
        tokens: Int,
        aneShare: Double? = nil,
        ane: ANEGraphBackend,
        device: any MTLDevice,
        deadlineSeconds: Double = 1.5
    ) async throws(EngineError) -> ChannelSplitANEFFN {
        guard let handoff = ANEWatchdogHandoff(device: device, deadlineSeconds: deadlineSeconds) else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "MTLSharedEvent handoff unavailable on this Metal device")
        }
        let arch = weights.architecture
        let width = arch.embeddingDimension
        let totalF = arch.feedForwardDimension(atLayer: index)
        let paddedTokens = ANEFullTransformer.paddedDecodeSequenceWidth(tokens)
        let effectiveShare = aneShare ?? hostRooflineShare(device: device, sequenceLength: paddedTokens)
        let (gpuChannels, aneChannels) = resolveChannelCounts(
            totalIntermediate: totalF, aneShare: effectiveShare)
        guard aneChannels > 0, gpuChannels > 0 else {
            throw EngineError.invalidShape(dimensions: [gpuChannels, aneChannels])
        }

        let geom = SplitGeometry(
            layerIndex: index, width: width, totalIntermediate: totalF,
            gpuChannels: gpuChannels, aneChannels: aneChannels,
            tokens: tokens, paddedANETokens: paddedTokens)
        let slices = try partitionWeights(geom: geom, weights: weights)
        let graph = try buildANEGraph(geom: geom, slices: slices, arch: arch)
        let compiled = try await ANEFeedForwardStage.compileANEGraph(graph, on: ane)
        return ChannelSplitANEFFN(
            geometry: geom, aneCompiled: compiled, handoff: handoff,
            gpuGate: slices.gpuGate, gpuUp: slices.gpuUp, gpuDown: slices.gpuDown,
            normGain: slices.normGain, normEpsilon: arch.normEpsilon, activation: arch.activation)
    }

    private struct WeightSlices {
        let gpuGate: TensorView
        let gpuUp: TensorView
        let gpuDown: TensorView
        let aneGate: TensorView
        let aneUp: TensorView
        let aneDown: TensorView
        let normGain: TensorView?
    }

    private static func partitionWeights(
        geom: SplitGeometry, weights: ModelWeights
    ) throws(EngineError) -> WeightSlices {
        let names = try LayerTensorNames(layer: geom.layerIndex, in: weights)
        let gateFull = try weights.view(of: names.gate).materialisedFloat32()
        let upFull = try weights.view(of: names.up).materialisedFloat32()
        let downFull = try weights.view(of: names.down).materialisedFloat32()
        let normGain = try names.feedForwardNorm.map { (n) throws(EngineError) in
            try weights.view(of: n)
        }
        let (width, gpuC, aneC, totalF) = (geom.width, geom.gpuChannels, geom.aneChannels, geom.totalIntermediate)

        let gpuGate = try makeFloat16View(
            name: "gpu.gate", shape: [width, gpuC], floats: Array(gateFull[0 ..< (gpuC * width)]))
        let gpuUp = try makeFloat16View(
            name: "gpu.up", shape: [width, gpuC], floats: Array(upFull[0 ..< (gpuC * width)]))
        let aneGate = try makeFloat16View(
            name: "ane.gate", shape: [width, aneC], floats: Array(gateFull[(gpuC * width)...]))
        let aneUp = try makeFloat16View(
            name: "ane.up", shape: [width, aneC], floats: Array(upFull[(gpuC * width)...]))

        var gpuDownFloats = [Float](repeating: 0, count: width * gpuC)
        var aneDownFloats = [Float](repeating: 0, count: width * aneC)
        for outRow in 0 ..< width {
            let srcBase = outRow * totalF
            let gDst = outRow * gpuC
            let aDst = outRow * aneC
            for c in 0 ..< gpuC { gpuDownFloats[gDst + c] = downFull[srcBase + c] }
            for c in 0 ..< aneC { aneDownFloats[aDst + c] = downFull[srcBase + gpuC + c] }
        }
        let gpuDown = try makeFloat16View(name: "gpu.down", shape: [gpuC, width], floats: gpuDownFloats)
        let aneDown = try makeFloat16View(name: "ane.down", shape: [aneC, width], floats: aneDownFloats)
        return WeightSlices(
            gpuGate: gpuGate, gpuUp: gpuUp, gpuDown: gpuDown,
            aneGate: aneGate, aneUp: aneUp, aneDown: aneDown, normGain: normGain)
    }

    private static func buildANEGraph(
        geom: SplitGeometry, slices: WeightSlices, arch: ArchitectureMetadata
    ) throws(EngineError) -> ComputeGraph {
        let name =
            "ane.split_ffn.blk\(geom.layerIndex).\(geom.width)x\(geom.aneChannels)@\(geom.paddedANETokens)"
        let spec = ANEFeedForwardStage.FFNBlockSpec(
            name: name, width: geom.width, ffnChannels: geom.aneChannels, tokens: geom.paddedANETokens,
            arch: arch, normGain: slices.normGain,
            weights: (slices.aneGate, slices.aneUp, slices.aneDown),
            includeResidualAdd: false, outputName: "partial_ane")
        return try ANEFeedForwardStage.buildFFNComputeGraph(spec)
    }

    /// Executes both the GPU channel slice (`0..<gpuChannels`) and the ANE channel slice (`gpuChannels..<F`)
    /// **concurrently**, validating the inverted-polarity `ANEWatchdogHandoff` `abortFlag` before merging.
    public func executeConcurrent(
        afterAttention: TensorView,
        gpuBackend: any ComputeBackend
    ) async throws(EngineError) -> MutableTensor {
        let width = geometry.width
        let tokens = geometry.tokens
        let paddedTokens = geometry.paddedANETokens
        let residualFloats = try afterAttention.materialisedFloat32()
        guard residualFloats.count == width * tokens else {
            throw EngineError.shapeMismatch(
                expected: [width * tokens], actual: [residualFloats.count])
        }

        let aneTask = Task<Result<(ANEWatchdogHandoff.JobTicket, [Float]), EngineError>, Never>
            .detached(priority: .userInitiated) {
                [aneCompiled, handoff] in
                guard let ticket = handoff.allocateJob() else {
                    return .failure(
                        .unsupportedOperation(
                            backend: ANEGraphBackend.backendIdentifier.rawValue,
                            operation: "ANEWatchdogHandoff retired"))
                }
                do throws(EngineError) {
                    let out = try Self.runANESlice(
                        compiled: aneCompiled, floats: residualFloats,
                        width: width, tokens: tokens, paddedTokens: paddedTokens)
                    handoff.complete(ticket, success: true)
                    return .success((ticket, out))
                } catch {
                    handoff.complete(ticket, success: false)
                    return .failure(error)
                }
            }

        let gpuPartial = try runGPUSlice(
            afterAttention: afterAttention, backend: gpuBackend, width: width, tokens: tokens)
        let (ticket, anePartial) = try await aneTask.value.get()
        // Inverted-polarity watchdog gate: never merge ANE output unless `abortFlag[slot] == 0`.
        guard handoff.isSlotOutputValid(ticket) else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "ANEWatchdogHandoff abortFlag stayed set for slot \(ticket.slotIndex)")
        }

        let summed = zip(residualFloats.indices, residualFloats)
            .map { i, r in r + gpuPartial[i] + anePartial[i] }
        return try RHTStateCodec.makeFloatTensor(summed, shape: [width, tokens])
    }

    /// Synchronous concurrent execution guarded by the 3-flight inverted-polarity `ANEWatchdogHandoff`.
    /// If `handoff` times out, fails, or leaves `abortFlag == 1`, fails open cleanly by returning `nil`
    /// so `LanguageModel` seamlessly runs pure AGX Metal FFN without corruption or stalling.
    public func executeSynchronous(
        afterAttention: TensorView,
        gpuBackend: any ComputeBackend
    ) throws(EngineError) -> MutableTensor? {
        guard let ticket = handoff.allocateJob() else { return nil }
        let width = geometry.width
        let tokens = geometry.tokens
        let paddedTokens = geometry.paddedANETokens
        let residualFloats = try afterAttention.materialisedFloat32()
        guard residualFloats.count == width * tokens else {
            handoff.complete(ticket, success: false)
            throw EngineError.shapeMismatch(
                expected: [width * tokens], actual: [residualFloats.count])
        }

        let box = ANEResultBox()
        let group = DispatchGroup()
        group.enter()
        let compiled = aneCompiled
        let activeHandoff = handoff
        DispatchQueue.global(qos: .userInitiated)
            .async {
                do throws(EngineError) {
                    let out = try Self.runANESlice(
                        compiled: compiled, floats: residualFloats,
                        width: width, tokens: tokens, paddedTokens: paddedTokens)
                    activeHandoff.complete(ticket, success: true)
                    box.set(.success(out))
                } catch {
                    activeHandoff.complete(ticket, success: false)
                    box.set(.failure(error))
                }
                group.leave()
            }

        let gpuPartial = try runGPUSlice(
            afterAttention: afterAttention, backend: gpuBackend, width: width, tokens: tokens)
        let waitResult = group.wait(timeout: .now() + handoff.deadlineSeconds)
        guard waitResult == .success,
            handoff.isSlotOutputValid(ticket),
            case .success(let anePartial)? = box.get()
        else {
            handoff.retire()
            return nil
        }

        let summed = zip(residualFloats.indices, residualFloats)
            .map { i, r in r + gpuPartial[i] + anePartial[i] }
        return try RHTStateCodec.makeFloatTensor(summed, shape: [width, tokens])
    }

    // MARK: - Helpers

    private static func runANESlice(
        compiled: ANECompiledGraph, floats: [Float], width: Int, tokens: Int, paddedTokens: Int
    ) throws(EngineError) -> [Float] {
        let input = padRowMajorInput(floats, width: width, tokens: tokens, paddedTokens: paddedTokens)
        let fullOut = try ANEFeedForwardStage.executeDirectRowMajor(
            compiled: compiled, inputName: "x", outputName: "partial_ane",
            floats: input, width: width, tokens: paddedTokens)
        guard paddedTokens > tokens else { return fullOut }
        return Array(fullOut[0 ..< (width * tokens)])
    }

    private func runGPUSlice(
        afterAttention: TensorView, backend: any ComputeBackend, width: Int, tokens: Int
    ) throws(EngineError) -> [Float] {
        let normed: TensorView
        var normBuf = MutableTensor(dataType: .float32, shape: try TensorShape([width, tokens]))
        if let gain = normGain {
            try Self.cpuRMSNorm(
                input: afterAttention, gain: gain, epsilon: normEpsilon,
                width: width, tokens: tokens, into: &normBuf)
            normed = try normBuf.view(named: "normed")
        } else {
            normed = afterAttention
        }
        let gateOut = try project(input: normed, weights: gpuGate, on: backend)
        let upOut = try project(input: normed, weights: gpuUp, on: backend)
        var gated = MutableTensor(
            dataType: .float32, shape: try TensorShape([geometry.gpuChannels, tokens]))
        try Self.cpuGatedActivation(
            up: upOut, gate: gateOut, kind: activation, into: &gated)
        let downOut = try project(
            input: try gated.view(named: "gated"), weights: gpuDown, on: backend)
        return try downOut.toFloat32Array()
    }

    private func project(
        input: TensorView, weights: TensorView, on backend: any ComputeBackend
    ) throws(EngineError) -> MutableTensor {
        let req = try MatrixMultiplyRequest(input: input, weights: weights)
        var out = MutableTensor(dataType: .float32, shape: req.outputShape)
        try backend.matrixMultiply(req, into: &out)
        return out
    }
}

private final class ANEResultBox: Sendable {
    private let state = Lock<Result<[Float], EngineError>?>(nil)
    func set(_ value: Result<[Float], EngineError>) { state.withLock { $0 = value } }
    func get() -> Result<[Float], EngineError>? { state.withLock { $0 } }
}
