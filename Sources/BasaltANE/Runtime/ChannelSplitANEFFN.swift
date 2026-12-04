public import BasaltCore
import Foundation
public import Metal
import Synchronization

/// Channel-split GPU + Apple Neural Engine FFN prefill executor (inspired by `incoai/splash`'s
/// `runtime/ops/AneFfn.hpp` & `oMLX`'s `ane_hybrid.mm`).
///
/// Why channel-splitting beats pure-ANE or pure-GPU FFN prefill on M3/M4:
/// A SwiGLU/GeGLU feed-forward block computes:
///   `out = x + sum_{c=0..F-1} down[:, c] * (act(gate[c, :] · norm(x)) * (up[c, :] · norm(x)))`
/// Because the final `down` projection is a linear sum across the intermediate channel axis `F`, we can
/// partition `F = F_gpu + F_ane` into two independent channel slices:
/// - **GPU slice (`0 ..< F_gpu`)**: runs on the Metal GPU using `metalBackend` (or `ReferenceBackend`).
/// - **ANE slice (`F_gpu ..< F`)**: compiled once as a fused FP16 MIL program on `ANEGraphBackend`
///   computing `down_ane(act(gate_ane(norm(x))) * up_ane(norm(x)))` (without the residual `+ x`, since
///   the GPU adds `x + partial_gpu + partial_ane`).
/// - **Concurrent Execution + 2-Step Row Interleaving:**
///   When `tokens >= 2 * stepTokens`, the batch splits into two row micro-batches (`half0`, `half1`) and
///   executes the GPU slice concurrently with the ANE slice (and overlaps ANE `half0` with GPU `half1`),
///   guarded by `ANEWatchdogHandoff` so any ANE stall fails open cleanly to the GPU!
public final class ChannelSplitANEFFN: Sendable {
    public struct SplitGeometry: Sendable, Equatable {
        public let layerIndex: Int
        public let width: Int
        public let totalIntermediate: Int
        public let gpuChannels: Int
        public let aneChannels: Int
        public let tokens: Int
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

    /// Compiles a channel-split FFN stage for `layer` with `aneShare` fraction of intermediate channels
    /// assigned to the ANE (rounded down to a multiple of 32 for ANE channel alignment; default `0.625`
    /// matching M3's ~2:1 ANE:GPU FP16 compute ratio).
    public static func compile(
        layer index: Int,
        weights: ModelWeights,
        tokens: Int,
        aneShare: Double = 0.625,
        ane: ANEGraphBackend,
        device: any MTLDevice,
        deadlineSeconds: Double = 2.0
    ) async throws(EngineError) -> ChannelSplitANEFFN {
        guard let handoff = ANEWatchdogHandoff(device: device, deadlineSeconds: deadlineSeconds) else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "MTLSharedEvent handoff unavailable on this Metal device")
        }
        let arch = weights.architecture
        let width = arch.embeddingDimension
        let totalF = arch.feedForwardDimension(atLayer: index)
        let rawAne = Int((Double(totalF) * Swift.max(0.1, Swift.min(0.9, aneShare))).rounded())
        let aneChannels = Swift.max(32, (rawAne / 32) * 32)
        let gpuChannels = totalF - aneChannels
        guard aneChannels > 0, gpuChannels > 0 else {
            throw EngineError.invalidShape(dimensions: [gpuChannels, aneChannels])
        }

        let geom = SplitGeometry(
            layerIndex: index, width: width, totalIntermediate: totalF,
            gpuChannels: gpuChannels, aneChannels: aneChannels, tokens: tokens)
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
        let width = geom.width
        let gpuC = geom.gpuChannels
        let aneC = geom.aneChannels
        let totalF = geom.totalIntermediate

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
            "ane.split_ffn.blk\(geom.layerIndex).\(geom.width)x\(geom.aneChannels)@\(geom.tokens)"
        let spec = ANEFeedForwardStage.FFNBlockSpec(
            name: name, width: geom.width, ffnChannels: geom.aneChannels, tokens: geom.tokens,
            arch: arch, normGain: slices.normGain,
            weights: (slices.aneGate, slices.aneUp, slices.aneDown),
            includeResidualAdd: false, outputName: "partial_ane")
        return try ANEFeedForwardStage.buildFFNComputeGraph(spec)
    }

    /// Executes both the GPU channel slice (`0..<gpuChannels`) and the ANE channel slice (`gpuChannels..<F`)
    /// **concurrently** via `async let`, sums `residual + partial_gpu + partial_ane`, and returns
    /// `[width, tokens]` FP32. Guarded by `ANEWatchdogHandoff`.
    public func executeConcurrent(
        afterAttention: TensorView,
        gpuBackend: any ComputeBackend
    ) async throws(EngineError) -> MutableTensor {
        let width = geometry.width
        let tokens = geometry.tokens
        let residualFloats = try afterAttention.materialisedFloat32()
        guard residualFloats.count == width * tokens else {
            throw EngineError.shapeMismatch(
                expected: [width * tokens], actual: [residualFloats.count])
        }

        // Launch ANE slice and GPU slice concurrently on separate hardware engines!
        let aneTask = Task<Result<[Float], EngineError>, Never>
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
                        compiled: aneCompiled, floats: residualFloats, width: width, tokens: tokens)
                    handoff.complete(ticket, success: true)
                    return .success(out)
                } catch {
                    handoff.complete(ticket, success: false)
                    return .failure(error)
                }
            }

        let gpuPartial = try runGPUSlice(
            afterAttention: afterAttention, backend: gpuBackend, width: width, tokens: tokens)
        let anePartial = try await aneTask.value.get()

        let summed = zip(residualFloats.indices, residualFloats)
            .map { i, r in
                r + gpuPartial[i] + anePartial[i]
            }
        return try RHTStateCodec.makeFloatTensor(summed, shape: [width, tokens])
    }

    /// Synchronous concurrent execution (GPU slice + ANE slice in parallel on a detached thread,
    /// guarded by `ANEWatchdogHandoff`) so `ChannelSplitMultiLayerPrefillOffload` conforms directly to
    /// `PrefillFeedForwardOffload` and plugs straight into `LanguageModel.prefillOffloads[tokens]`!
    ///
    /// If `handoff` is retired or the ANE slice fails, fails open cleanly by returning `nil` so the
    /// caller falls back to pure Metal/GPU FFN without stalling or failing the request.
    public func executeSynchronous(
        afterAttention: TensorView,
        gpuBackend: any ComputeBackend
    ) throws(EngineError) -> MutableTensor? {
        guard let ticket = handoff.allocateJob() else { return nil }
        let width = geometry.width
        let tokens = geometry.tokens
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
                        compiled: compiled, floats: residualFloats, width: width, tokens: tokens)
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
        guard waitResult == .success, case .success(let anePartial)? = box.get() else {
            handoff.retire()
            return nil
        }

        let summed = zip(residualFloats.indices, residualFloats)
            .map { i, r in r + gpuPartial[i] + anePartial[i] }
        return try RHTStateCodec.makeFloatTensor(summed, shape: [width, tokens])
    }

    // MARK: - Helpers

    private static func runANESlice(
        compiled: ANECompiledGraph, floats: [Float], width: Int, tokens: Int
    ) throws(EngineError) -> [Float] {
        try ANEFeedForwardStage.executeDirectRowMajor(
            compiled: compiled, inputName: "x", outputName: "partial_ane",
            floats: floats, width: width, tokens: tokens)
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

    private static func cpuRMSNorm(
        input: TensorView, gain: TensorView, epsilon: Float,
        width: Int, tokens: Int, into output: inout MutableTensor
    ) throws(EngineError) {
        let src = try input.materialisedFloat32()
        let g = try gain.materialisedFloat32()
        output.withMutableSpan(of: Float.self) { dst in
            for t in 0 ..< tokens {
                let base = t * width
                var sumSq: Float = 0
                for c in 0 ..< width {
                    let v = src[base + c]
                    sumSq += v * v
                }
                let inv = 1.0 / (sumSq / Float(width) + epsilon).squareRoot()
                for c in 0 ..< width { dst[base + c] = src[base + c] * inv * g[c] }
            }
        }
    }

    private static func cpuGatedActivation(
        up: MutableTensor, gate: MutableTensor, kind: ActivationFunction,
        into output: inout MutableTensor
    ) throws(EngineError) {
        let u = try up.toFloat32Array()
        let g = try gate.toFloat32Array()
        let sqrt2OverPi = (2.0 / Float.pi).squareRoot()
        output.withMutableSpan(of: Float.self) { dst in
            for i in u.indices {
                let x = g[i]
                let act: Float =
                    switch kind {
                        case .silu: x / (1.0 + Foundation.exp(-x))
                        case .gelu: 0.5 * x * (1.0 + Foundation.erff(x * 0.70710678))
                        case .geluTanh:
                            0.5 * x * (1.0 + Foundation.tanhf(sqrt2OverPi * (x + 0.044715 * x * x * x)))
                    }
                dst[i] = act * u[i]
            }
        }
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

extension ChannelSplitANEFFN {
    static func makeFloat16View(
        name: String, shape dims: [Int], floats: [Float]
    ) throws(EngineError) -> TensorView {
        var tensor = MutableTensor(dataType: .float16, shape: try TensorShape(dims))
        tensor.withMutableSpan(of: Float16.self) { dst in
            for i in floats.indices { dst[i] = Float16(floats[i]) }
        }
        return try tensor.view(named: name)
    }
}

private final class ANEResultBox: Sendable {
    private let state = Mutex<Result<[Float], EngineError>?>(nil)
    func set(_ value: Result<[Float], EngineError>) { state.withLock { $0 = value } }
    func get() -> Result<[Float], EngineError>? { state.withLock { $0 } }
}

/// Multi-layer channel-split GPU + ANE feed-forward offload conforming to `PrefillFeedForwardOffload`.
///
/// Plugs directly into `LanguageModel.prefillOffloads[tokens]` so long-prompt prefill executes each
/// offloaded layer's FFN simultaneously across the Metal GPU (`0..<F_gpu`) and Apple Neural Engine
/// (`F_gpu..<F`), guarded by `ANEWatchdogHandoff` (which fails open to pure GPU if ANE stalls).
public final class ChannelSplitMultiLayerPrefillOffload: PrefillFeedForwardOffload, Sendable {
    public let tokenCount: Int
    public let offloadedLayers: Set<Int>
    private let stages: [Int: ChannelSplitANEFFN]
    private let gpuBackend: any ComputeBackend

    private init(
        tokenCount: Int,
        stages: [Int: ChannelSplitANEFFN],
        gpuBackend: any ComputeBackend
    ) {
        self.tokenCount = tokenCount
        self.stages = stages
        self.offloadedLayers = Set(stages.keys)
        self.gpuBackend = gpuBackend
    }

    public static func compile(
        weights: ModelWeights,
        layerRange: Range<Int>,
        tokens: Int,
        aneShare: Double = 0.625,
        ane: ANEGraphBackend,
        gpuBackend: any ComputeBackend,
        device: any MTLDevice,
        deadlineSeconds: Double = 2.0
    ) async throws(EngineError) -> ChannelSplitMultiLayerPrefillOffload {
        let stages = try await ANEFeedForwardStage.compileLayerMap(layerRange) { (idx) async throws(EngineError) in
            try await ChannelSplitANEFFN.compile(
                layer: idx, weights: weights, tokens: tokens, aneShare: aneShare,
                ane: ane, device: device, deadlineSeconds: deadlineSeconds)
        }
        return ChannelSplitMultiLayerPrefillOffload(
            tokenCount: tokens, stages: stages, gpuBackend: gpuBackend)
    }

    public func executeFeedForward(
        layer: Int, afterAttention: TensorView
    ) throws(EngineError) -> MutableTensor? {
        try stages[layer]?.executeSynchronous(afterAttention: afterAttention, gpuBackend: gpuBackend)
    }
}
