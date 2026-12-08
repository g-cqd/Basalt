import BasaltCore
import Foundation
import Testing

@testable import BasaltEngine

/// The arithmetic of teacher-forced scoring, without a model.
@Suite("Continuation scoring")
struct ScoringTests {
    private func score(_ token: Int, _ logits: [Float]) -> (Float, Bool) {
        let result = LanguageModel.score(of: token, in: logits[...])
        return (result.logprob, result.isTop)
    }

    @Test func `a token's log probability is its log softmax, and the top token is marked`() {
        let logits: [Float] = [1, 3, 2]
        let normaliser = Float(log(exp(1.0) + exp(3.0) + exp(2.0)))
        let (top, isTop) = score(1, logits)
        #expect(abs(top - (3 - normaliser)) < 1e-5)
        #expect(isTop)
        let (low, isLow) = score(0, logits)
        #expect(abs(low - (1 - normaliser)) < 1e-5)
        #expect(!isLow)
        // Probabilities over the vocabulary add up to one.
        let total = (0 ..< 3).map { exp(Double(score($0, logits).0)) }.reduce(0, +)
        #expect(abs(total - 1) < 1e-5)
        #expect(score(7, logits).0 == -.infinity)
    }

    @Test func `large logits do not overflow`() {
        let logits: [Float] = [1000, 999, -1000]
        let (logprob, isTop) = score(0, logits)
        #expect(logprob.isFinite && logprob < 0 && logprob > -1)
        #expect(isTop)
    }
}

extension LiveReasoningCheckpoint {
    /// Scoring agrees with generation: the text the model writes greedily is, token by token, its top choice.
    @Suite("Continuation scoring on a live checkpoint")
    struct ScoringLiveTests {
        @Test func `a greedy answer scores as the top token everywhere, a wrong one does not`() async throws {
            guard let path = LiveReasoningCheckpoint.path else { return }
            let session = try await BasaltEngineSession(
                modelPath: path, contextCapacity: 1024, slotCount: 1, acceleratorMode: .metal)
            let request = ChatGenerationRequest(
                messages: [
                    (role: "user", content: "Count from 1 to 12, separated by commas. Reply with the list only.")
                ],
                maxTokens: 40, temperature: 0, thinking: .disabled)
            let answer = try await session.generate(request).text
            let scored = try await session.score(request, continuation: answer)
            print(
                "[score] greedy answer \(answer.debugDescription): \(scored.tokens.count) tokens, mean \(scored.mean)")
            #expect(!scored.tokens.isEmpty)
            let allTop = scored.greedy.allSatisfy { $0 }
            let allNonPositive = scored.logprobs.allSatisfy { $0 <= 0 }
            #expect(allTop, "tokens that were not the top choice: \(scored.pieces)")
            #expect(allNonPositive)

            // Batched teacher forcing reads the same probabilities as one decode step a token.
            let promptTokens = await session.promptTokens(for: request)
            let batched = try await session.score(prompt: promptTokens, continuation: scored.tokens)
            let stepwise = try await session.score(prompt: promptTokens, continuation: scored.tokens, stepwise: true)
            let largest = zip(batched.logprobs, stepwise.logprobs).map { abs($0 - $1) }.max() ?? 0
            print("[score] batched vs stepwise: largest difference \(largest)")
            #expect(largest < 0.05)
            #expect(batched.greedy == stepwise.greedy)

            let wrong = try await session.score(request, continuation: "1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12")
            print("[score] shuffled answer: mean \(wrong.mean), \(wrong.greedy.filter { !$0 }.count) tokens not top")
            #expect(wrong.mean < scored.mean)
            #expect(wrong.greedy.contains(false))
        }
    }
}
