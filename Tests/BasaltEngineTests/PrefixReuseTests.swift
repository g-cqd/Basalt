import BasaltCore
import Foundation
import Testing

@testable import BasaltEngine

/// Prompt reuse across requests: a later request that starts with an earlier one's prompt prefills only the rest, and
/// answers exactly what a session that never saw the earlier request answers. Dense models truncate the cached keys and
/// values; hybrid ones restore the prefix checkpoint the earlier stream saved at its prompt boundary.
@Suite("Prompt reuse across requests", .serialized)
struct PrefixReuseTests {
    static let hybrid = "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf"
    static let dense = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"

    private static func session(_ path: String) async throws -> BasaltEngineSession {
        try await BasaltEngineSession(modelPath: path, contextCapacity: 1024, slotCount: 1, acceleratorMode: .metal)
    }

    private static func chat(_ messages: [(role: String, content: String)]) -> ChatGenerationRequest {
        ChatGenerationRequest(messages: messages, maxTokens: 24, temperature: 0, thinking: .disabled)
    }

    /// Two turns on one session, then the second turn alone on a fresh one.
    private static func secondTurn(_ path: String) async throws -> (
        reused: BasaltEngineSession.GenerationResult, fresh: BasaltEngineSession.GenerationResult
    ) {
        let first: [(role: String, content: String)] = [
            (role: "system", content: "You are a terse assistant. Answer in one sentence."),
            (role: "user", content: "Name a prime number between 10 and 20.")
        ]
        let warm = try await session(path)
        let opening = try await warm.generate(chat(first))
        let next =
            first + [
                (role: "assistant", content: opening.text), (role: "user", content: "And one between 20 and 30?")
            ]
        let reused = try await warm.generate(chat(next))
        let fresh = try await session(path).generate(chat(next))
        return (reused, fresh)
    }

    @Test func `a hybrid model's second turn restores the first turn's prompt and answers the same`() async throws {
        guard FileManager.default.fileExists(atPath: Self.hybrid) else { return }
        let (reused, fresh) = try await Self.secondTurn(Self.hybrid)
        print("[reuse] hybrid: \(reused.cachedPromptTokens) of \(reused.promptTokens) prompt tokens reused")
        #expect(fresh.cachedPromptTokens == 0)
        #expect(reused.cachedPromptTokens > 0)
        #expect(reused.cachedPromptTokens < reused.promptTokens)
        #expect(reused.text == fresh.text)
    }

    @Test func `a dense model's second turn reuses its keys and values and answers the same`() async throws {
        guard FileManager.default.fileExists(atPath: Self.dense) else { return }
        let (reused, fresh) = try await Self.secondTurn(Self.dense)
        print("[reuse] dense: \(reused.cachedPromptTokens) of \(reused.promptTokens) prompt tokens reused")
        #expect(reused.cachedPromptTokens > 0)
        #expect(reused.text == fresh.text)
    }

    @Test func `the same raw prompt twice reuses all but its last token`() async throws {
        guard FileManager.default.fileExists(atPath: Self.hybrid) else { return }
        let session = try await Self.session(Self.hybrid)
        let request = ChatGenerationRequest(
            rawPrompt: "The three primary colours of light are", maxTokens: 16, temperature: 0)
        let first = try await session.generate(request)
        let second = try await session.generate(request)
        #expect(first.cachedPromptTokens == 0)
        #expect(second.cachedPromptTokens == second.promptTokens - 1)
        #expect(second.text == first.text)
    }

    @Test func `log-probabilities: one a token, each the top choice under greedy decoding, spelling the answer`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.dense) else { return }
        let session = try await Self.session(Self.dense)
        let request = ChatGenerationRequest(
            messages: [(role: "user", content: "Name three colours.")], maxTokens: 12, temperature: 0, logprobs: 3)
        let result = try await session.generate(request)
        #expect(result.logprobs.count == result.completionTokens)
        #expect(result.logprobs.allSatisfy { $0.top.count == 3 && $0.logprob <= 0 })
        #expect(result.logprobs.allSatisfy { abs($0.logprob - $0.top[0].logprob) < 1e-4 && $0.text == $0.top[0].text })
        #expect(result.logprobs.map(\.text).joined() == result.text)
        let plain = try await session.generate(
            ChatGenerationRequest(
                messages: [(role: "user", content: "Name three colours.")], maxTokens: 12, temperature: 0))
        #expect(plain.logprobs.isEmpty && plain.text == result.text)
    }
}
