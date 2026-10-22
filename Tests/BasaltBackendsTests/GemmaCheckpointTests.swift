import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

/// A real Gemma, greedily decoded, against llama.cpp's answer for the same
/// tokens.
///
/// Every other test in this package checks a term against arithmetic written out
/// beside it, which is the only way to prove a term is *applied*. This one asks
/// the other question — whether all of them together add up to the checkpoint —
/// and the only honest oracle for that is a second engine.
///
/// **Why this suite is Gemma's and not llama's.** `EndToEndTests` already runs
/// SmolLM2 and TinyLlama, and both are the llama shape: SiLU, interleaved
/// rotation, no embedding scale, no per-head normalisation. Everything this
/// engine does *differently* for a Gemma — the `sqrt(d)` scale on the way in,
/// the tanh-approximated GeLU, the halved rotary pairing, multi-query attention
/// at a head width of 256 — is untested by those two, and each of them is
/// fluent-and-wrong when dropped. Running one real Gemma is what turns that list
/// from an argument into a measurement.
///
/// The expectation below was produced by
/// `llama-server -m gemma-2b-it-q4_k_m.gguf` (llama.cpp b2.30.0, Metal and CPU
/// agreeing) at `temperature: 0, top_k: 1`, given the same token identifiers
/// rather than the same string, so nothing about tokenisation is folded into the
/// comparison. Its top-5 log-probabilities agree with this engine's to about
/// 0.02 nats at every position, which is the difference two Q4_K matmul
/// implementations make and not the difference a missing term makes.
@Suite("A real Gemma")
struct GemmaCheckpointTests {
    /// `<bos>The capital of France is`, as both engines tokenise it.
    private let prompt = [2, 714, 6037, 576, 6081, 603]

    /// llama.cpp's greedy continuation, ending at its own end-of-sequence.
    private let expected = [
        7127, 235265, 109, 21404, 235269, 1517, 603, 573, 6037, 576, 6081, 235292, 109, 29437, 1
    ]

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    @Test func `greedy decoding agrees with llama_cpp token for token`() throws {
        let url = try ModelFixtures.require(
            ModelFixtures.gemma,
            "download lmstudio-ai/gemma-2b-it-GGUF/gemma-2b-it-q4_k_m.gguf into /tmp/basalt-models")
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        // The four things that make it a Gemma rather than a llama, asserted
        // before a token is generated so that a failure below is about the
        // arithmetic rather than about what was read.
        #expect(weights.architecture.architecture == "gemma")
        #expect(weights.architecture.ropePairing == RotaryPairing.halved)
        #expect(weights.architecture.activation == ActivationFunction.geluTanh)
        #expect(weights.architecture.keyValueHeadCount == 1)
        #expect(
            try ArchitectureSupport(of: weights).embeddingScale
                == Float(weights.architecture.embeddingDimension).squareRoot())

        let model = try LanguageModel(weights: weights, dispatcher: dispatcher())
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture,
                capacity: prompt.count + expected.count, budgetBytes: 1 << 30))

        var tokens = prompt
        var produced: [Int] = []
        for _ in 0 ..< expected.count {
            let logits = try model.logitsOfLastPosition(
                tokens: produced.isEmpty ? prompt : [tokens[tokens.count - 1]],
                positions: produced.isEmpty
                    ? Array(0 ..< prompt.count) : [tokens.count - 1],
                cache: cache)
            let next = SamplingPolicy.argmax(logits)
            produced.append(next)
            tokens.append(next)
        }
        let agreed = zip(produced, expected).prefix { $0.0 == $0.1 }.count
        #expect(produced == expected, "agreed on \(agreed) of \(expected.count) tokens")
    }
}
