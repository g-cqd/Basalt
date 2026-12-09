import BasaltBackends
import BasaltFormats
import BasaltText
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Multi-sequence weight-sharing batched decode (`LanguageModel.preparingBatchedDecode` + `logitsOfBatch`):
/// `B` independent prompts of different lengths share one weight sweep (`gemv2_` / `gemv_skinny_`) while each
/// sequence attends over and updates its own `MetalKeyValueCache` (and recurrent GatedDeltaNet state on hybrids).
@Suite("Weight-sharing multi-sequence batched decode", .serialized)
struct MetalBatchedDecodeTests {
    static let models: [(name: String, path: String)] = [
        ("dense", "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"),
        ("hybrid", "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf")
    ]

    static let prompts = [
        "The capital of France is",
        "In Swift, an actor isolates mutable state so that",
        "Three prime numbers greater than ten are 11, 13, and",
        "Water boils at"
    ]

    @Test(arguments: [0, 1], [2, 4])
    func `batched multi-sequence decode matches independent single-sequence decode`(
        modelIndex: Int, batchSize: Int
    ) async throws {
        let (label, path) = Self.models[modelIndex]
        guard FileManager.default.fileExists(atPath: path), let backend = MetalFixtures.backend() else { return }

        let loaded = try GGUFFormat.load(at: URL(fileURLWithPath: path))
        let tokenizer = try GGUFTokenizer(metadata: loaded.metadata)
        let dispatcher = BackendDispatcher(backends: [backend, ReferenceBackend()])
        var model = try LanguageModel(weights: loaded, dispatcher: dispatcher)
        let shape = try KeyValueCacheShape(
            architecture: loaded.architecture, capacity: 256, budgetBytes: 64 << 20, support: model.support)
        let probeCache = try MetalKeyValueCache(shape: shape, on: backend)
        let (withDecode, _) = await model.preparingDecode(over: probeCache)
        let (prepared, declined) = await withDecode.preparingBatchedDecode(widths: [batchSize], over: probeCache)
        model = prepared
        #expect(declined.isEmpty, "\(label) B=\(batchSize) declined: \(declined)")
        let compiled = try #require(model.compiledBatchedDecodes[batchSize])

        // Confirm the compiled batched program has zero schedule hazards.
        if let metalGraph = compiled.compiled as? MetalCompiledGraph {
            let hazards = MetalGraphSchedule.objections(
                to: Array(metalGraph.program.steps.indices), of: metalGraph.program.steps,
                cut: metalGraph.program.groups)
            #expect(hazards.isEmpty, "\(label) B=\(batchSize) schedule hazards: \(hazards.prefix(3))")
        }

        // Tokenize `batchSize` prompts of genuinely different lengths.
        let sequences = Self.prompts.prefix(batchSize).map { tokenizer.encode($0) }
        #expect(Set(sequences.map(\.count)).count == batchSize)

        // 1. Reference: run each sequence independently through single-sequence decode.
        let steps = 12
        var refTokens: [[Int]] = []
        var refFirstLogits: [[Float]] = []
        let seqStart = ContinuousClock.now
        for seq in sequences {
            let cache = try MetalKeyValueCache(shape: shape, on: backend)
            let prefillLogits = try model.logitsOfLastPosition(
                tokens: seq, positions: Array(0 ..< seq.count), cache: cache)
            var next = SamplingPolicy.argmax(prefillLogits)
            var generated = [next]
            var pos = seq.count
            for step in 0 ..< steps {
                let logits = try model.logitsOfLastPosition(tokens: [next], positions: [pos], cache: cache)
                if step == 0 { refFirstLogits.append(logits) }
                next = SamplingPolicy.argmax(logits)
                generated.append(next)
                pos += 1
            }
            refTokens.append(generated)
        }
        let seqElapsed = ContinuousClock.now - seqStart

        // 2. Batched: prefill each cache independently, then step all `batchSize` caches together via logitsOfBatch.
        var caches: [MetalKeyValueCache] = []
        var curTokens: [Int] = []
        var curPositions: [Int] = []
        var gotTokens: [[Int]] = []
        for seq in sequences {
            let cache = try MetalKeyValueCache(shape: shape, on: backend)
            let prefillLogits = try model.logitsOfLastPosition(
                tokens: seq, positions: Array(0 ..< seq.count), cache: cache)
            let first = SamplingPolicy.argmax(prefillLogits)
            caches.append(cache)
            curTokens.append(first)
            curPositions.append(seq.count)
            gotTokens.append([first])
        }
        var maxLogitDiff: Float = 0
        let batchStart = ContinuousClock.now
        for step in 0 ..< steps {
            let batchLogits = try model.logitsOfBatch(
                tokens: curTokens, positions: curPositions, caches: caches)
            #expect(batchLogits.count == batchSize)
            for i in 0 ..< batchSize {
                if step == 0 {
                    let diff = zip(batchLogits[i], refFirstLogits[i]).map { abs($0 - $1) }.max() ?? .infinity
                    maxLogitDiff = Swift.max(maxLogitDiff, diff)
                }
                let next = SamplingPolicy.argmax(batchLogits[i])
                gotTokens[i].append(next)
                curTokens[i] = next
                curPositions[i] += 1
            }
        }
        let batchElapsed = ContinuousClock.now - batchStart
        let seqMs = Double(seqElapsed.components.seconds) * 1e3 + Double(seqElapsed.components.attoseconds) * 1e-15
        let batMs = Double(batchElapsed.components.seconds) * 1e3 + Double(batchElapsed.components.attoseconds) * 1e-15
        print(
            "[batched] \(label) B=\(batchSize): maxFirstLogitDiff=\(maxLogitDiff) "
                + "batchDecode=\(Int(batMs))ms (seq=\(Int(seqMs))ms, gpuAvg=\(Int(compiled.averageDeviceSeconds * 1e5)/100)ms/wave)"
        )
        #expect(maxLogitDiff < 5e-2, "\(label) B=\(batchSize) maxLogitDiff=\(maxLogitDiff)")
        for i in 0 ..< batchSize {
            #expect(gotTokens[i] == refTokens[i], "\(label) B=\(batchSize) seq \(i) diverged")
        }
    }
}
