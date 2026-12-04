import BasaltANE
import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Metal
import Testing

@Suite("Splash-style ANEWatchdogHandoff & ChannelSplitANEFFN")
struct ANEChannelSplitAndWatchdogTests {
    private static let smolPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-f16.gguf"

    @Test
    func `ANEWatchdogHandoff allocates monotonic tickets and fails open on retirement or deadline expiry`()
        async throws
    {
        guard let dev = MTLCreateSystemDefaultDevice(),
            let handoff = ANEWatchdogHandoff(device: dev, deadlineSeconds: 0.15)
        else { return }

        let t1 = try #require(handoff.allocateJob())
        #expect(t1.readyValue == 1)
        #expect(t1.doneValue == 2)
        handoff.complete(t1, success: true)
        #expect(!handoff.isRetired)

        // Allocate a second job and let its deadline expire -> must auto-retire and raise event >= doneValue!
        let t2 = try #require(handoff.allocateJob())
        #expect(t2.doneValue == 4)
        try await Task.sleep(for: .milliseconds(250))
        #expect(handoff.isRetired)
        #expect(handoff.pair.signalEvent.signaledValue >= t2.doneValue)
        #expect(handoff.allocateJob() == nil)
    }

    @Test
    func `ChannelSplitANEFFN executes GPU + ANE channel slices concurrently and matches single-engine FFN oracle`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.smolPath),
            let dev = MTLCreateSystemDefaultDevice(),
            case .available(let aneB) = ANEGraphBackend.probe(calibration: .appleM1),
            let ane = aneB as? ANEGraphBackend
        else { return }
        let peerBackend = ReferenceBackend()

        let weights = try ModelLoader(formats: [GGUFFormat.self])
            .load(
                at: URL(fileURLWithPath: Self.smolPath))
        let tokens = 32
        let width = weights.architecture.embeddingDimension

        let split = try await ChannelSplitANEFFN.compile(
            layer: 0, weights: weights, tokens: tokens, aneShare: 0.625,
            ane: ane, device: dev)
        #expect(split.geometry.gpuChannels + split.geometry.aneChannels == split.geometry.totalIntermediate)
        #expect(split.geometry.aneChannels > 0 && split.geometry.gpuChannels > 0)

        // Build deterministic input `[width, tokens]`
        var input = MutableTensor(dataType: .float32, shape: try TensorShape([width, tokens]))
        var rng = SeededGenerator(seed: 42)
        input.withMutableSpan(of: Float.self) { span in
            for i in 0 ..< span.count {
                span[i] = (Float(rng.next() & 0xFFFF) / 65535.0 - 0.5) * 0.5
            }
        }
        let inView = try input.view(named: "x")

        // 1. Concurrent peer-engine + ANE channel-split execution
        let splitOut = try await split.executeConcurrent(
            afterAttention: inView, gpuBackend: peerBackend)
        let produced = try splitOut.toFloat32Array()

        // 2. Full ANE FFN oracle on the exact same layer & input
        let bridge = try #require(HeterogeneousLayerBridge(device: dev))
        let fullStage = try await ANEFeedForwardStage.compile(
            layer: 0, weights: weights, tokens: tokens, ane: ane, bridge: bridge)
        let oracleOut = try fullStage.executeDirect(afterAttention: inView)
        let expected = try oracleOut.toFloat32Array()

        #expect(produced.count == expected.count)
        var maxDiff: Float = 0
        var dot: Double = 0
        var normA: Double = 0
        var normB: Double = 0
        for i in produced.indices {
            let a = Double(produced[i])
            let b = Double(expected[i])
            maxDiff = Swift.max(maxDiff, abs(produced[i] - expected[i]))
            dot += a * b
            normA += a * a
            normB += b * b
        }
        let cosine = dot / (normA.squareRoot() * normB.squareRoot())
        #expect(cosine > 0.9999, "ChannelSplitANEFFN cosine similarity \(cosine) below 0.9999")
        #expect(
            maxDiff < 0.15,
            "ChannelSplitANEFFN (GPU \(split.geometry.gpuChannels) + ANE \(split.geometry.aneChannels)) diverged from full FFN: maxDiff=\(maxDiff)"
        )

        // 3. Verify `ChannelSplitMultiLayerPrefillOffload` plugs directly into `LanguageModel.prefillOffloads`
        let offload = try await ChannelSplitMultiLayerPrefillOffload.compile(
            weights: weights, layerRange: 0 ..< 2, tokens: tokens, aneShare: 0.625,
            ane: ane, gpuBackend: peerBackend, device: dev)
        let dispatcher = BackendDispatcher(backends: [peerBackend])
        var heteroModel = try LanguageModel(weights: weights, dispatcher: dispatcher)
        heteroModel.prefillOffloads[tokens] = offload
        let refModel = try LanguageModel(weights: weights, dispatcher: dispatcher)

        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 128, storage: .none(.float32),
            eviction: .refuse, budgetBytes: 64 << 20)
        let cHetero = try InMemoryKeyValueCache(shape: shape)
        let cRef = try InMemoryKeyValueCache(shape: shape)
        let prompt = Array(1 ... tokens)
        let positions = Array(0 ..< tokens)
        let heteroLogits = try heteroModel.logitsOfLastPosition(
            tokens: prompt, positions: positions, cache: cHetero)
        let refLogits = try refModel.logitsOfLastPosition(
            tokens: prompt, positions: positions, cache: cRef)
        #expect(SamplingPolicy.argmax(heteroLogits) == SamplingPolicy.argmax(refLogits))

        // 4. Auto-chunking: arbitrary prompt length (2*tokens + 3 = 19) decomposes cleanly across
        //    the installed 8-token offload (8 + 8) + 3-token tail without recompiling ANE!
        cHetero.reset()
        cRef.reset()
        let longPrompt = Array(1 ... (2 * tokens + 3))
        let longPositions = Array(0 ..< longPrompt.count)
        let chunkedLogits = try heteroModel.logitsOfLastPosition(
            tokens: longPrompt, positions: longPositions, cache: cHetero)
        let refLongLogits = try refModel.logitsOfLastPosition(
            tokens: longPrompt, positions: longPositions, cache: cRef)
        #expect(cHetero.length(ofLayer: 0) == longPrompt.count)
        #expect(SamplingPolicy.argmax(chunkedLogits) == SamplingPolicy.argmax(refLongLogits))
    }
}
