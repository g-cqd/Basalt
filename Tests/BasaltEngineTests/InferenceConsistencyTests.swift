import BasaltCore
import Foundation
import Testing

@testable import BasaltEngine

/// Cross-path inference consistency: the same prompt under greedy decoding must produce the same tokens and
/// log-probabilities regardless of which execution path runs (single-step vs chained decode, speculative vs plain,
/// live generation logprobs vs teacher-forced batched scoring, direct core stream vs engine session).
@Suite("Cross-path inference consistency", .serialized)
struct InferenceConsistencyTests {
    static let models: [(name: String, path: String)] = [
        ("dense", "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"),
        ("hybrid", "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf")
    ]

    private static func session(_ path: String) async throws -> BasaltEngineSession {
        try await BasaltEngineSession(modelPath: path, contextCapacity: 1024, slotCount: 1, acceleratorMode: .metal)
    }

    @Test(arguments: [0, 1])
    func `single-step, chained, speculative, logprobs and teacher-forced scoring agree`(index: Int) async throws {
        let (label, path) = Self.models[index]
        guard FileManager.default.fileExists(atPath: path) else { return }

        let session = try await Self.session(path)
        let messages = [(role: "user", content: "List the first four prime numbers, separated by commas.")]
        let base = ChatGenerationRequest(
            messages: messages, maxTokens: 20, temperature: 0, speculate: false, thinking: .disabled)
        let speculative = ChatGenerationRequest(
            messages: messages, maxTokens: 20, temperature: 0, speculate: true, thinking: .disabled)
        let withLogprobs = ChatGenerationRequest(
            messages: messages, maxTokens: 20, temperature: 0, speculate: false, thinking: .disabled, logprobs: 3)

        let plainResult = try await session.generate(base)
        let specResult = try await session.generate(speculative)
        let lpResult = try await session.generate(withLogprobs)

        #expect(!plainResult.text.isEmpty, "\(label): empty answer")
        #expect(specResult.text == plainResult.text, "\(label): speculative diverged from plain greedy")
        #expect(lpResult.text == plainResult.text, "\(label): logprobs path diverged from plain greedy")
        #expect(lpResult.logprobs.count == lpResult.completionTokens)

        // Every generated token's log-probability must match teacher-forced batched scoring of the same reply.
        let scored = try await session.score(base, continuation: plainResult.text)
        #expect(scored.tokens.count == lpResult.logprobs.count, "\(label): token count mismatch with teacher forcing")
        let maxDiff = zip(lpResult.logprobs.map(\.logprob), scored.logprobs).map { abs($0 - $1) }.max() ?? .infinity
        print(
            "[consistency] \(label): text=\(plainResult.text.debugDescription) "
                + "tokens=\(scored.tokens.count) maxLogprobDiff=\(maxDiff)"
        )
        #expect(maxDiff < 1e-2, "\(label): generation vs teacher-forced logprob diff \(maxDiff)")
        #expect(scored.greedy.allSatisfy { $0 }, "\(label): greedy answer was not top choice at every scored position")

        // Direct BasaltCore.LanguageModel.stream with decodeBatch 1 vs 8 on the exact same prompt tokens.
        let prompt = await session.promptTokens(for: base)
        let model = await session.model
        let stop = session.tokenizer.stopTokens
        var singleTokens: [Int] = []
        let singleCache = try await session.makeCache()
        for try await token in try model.stream(
            prompt: prompt,
            options: GenerationOptions(maximumTokens: 20, policy: .greedy, stopTokens: stop, decodeBatch: 1),
            cache: singleCache)
        {
            if stop.contains(token) { break }
            singleTokens.append(token)
        }
        var chainedTokens: [Int] = []
        let chainedCache = try await session.makeCache()
        for try await token in try model.stream(
            prompt: prompt,
            options: GenerationOptions(maximumTokens: 20, policy: .greedy, stopTokens: stop, decodeBatch: 8),
            cache: chainedCache)
        {
            if stop.contains(token) { break }
            chainedTokens.append(token)
        }
        #expect(chainedTokens == singleTokens, "\(label): chained decode diverged from single-step")
        #expect(session.tokenizer.decode(singleTokens) == plainResult.text, "\(label): core stream != engine text")
    }
}
