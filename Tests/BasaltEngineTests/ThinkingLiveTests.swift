import BasaltCore
import BasaltEngine
import Foundation
import Testing

/// Suites that load a live reasoning checkpoint, one at a time: two 9B models do not fit a 16 GB machine's GPU
/// together, and suites otherwise run in parallel.
///
/// Opt-in (`BASALT_LIVE=1`) as well as gated on the file: a 9B model decodes a few tokens a second on a base M3,
/// so these take minutes. Ornith-1.5 is the Qwen3.5 convention — the prompt opens the block and
/// `enable_thinking` switches it off — and the Qwen3-Coder tool-call syntax.
@Suite("Live reasoning checkpoint", .serialized)
enum LiveReasoningCheckpoint {
    static let candidates = [
        "/tmp/basalt-models/Ornith-1.5-9B-Q4_K_M.gguf", "/tmp/basalt-models/Ornith-1.5-9B-Q5_K_M.gguf"
    ]

    static var path: String? {
        guard ProcessInfo.processInfo.environment["BASALT_LIVE"] != nil else { return nil }
        return candidates.first { FileManager.default.fileExists(atPath: $0) }
    }
}

/// Thinking on a real reasoning checkpoint, through the session as the server drives it — the convention the
/// engine must get most right, because the model's output then never contains an opening tag to find.
extension LiveReasoningCheckpoint {
    @Suite("Thinking on a live reasoning checkpoint")
    struct ThinkingLiveTests {
        static var path: String? { LiveReasoningCheckpoint.path }

        static let question: [(role: String, content: String)] = [
            (role: "user", content: "What is 17 * 23? Reply with only the number.")
        ]

        private static func session(_ path: String) async throws -> BasaltEngineSession {
            try await BasaltEngineSession(
                modelPath: path, contextCapacity: 1024, slotCount: 1, acceleratorMode: .metal)
        }

        @Test func `a budgeted thought is closed for the model, and the answer carries no tags`() async throws {
            guard let path = Self.path else { return }
            let session = try await Self.session(path)
            let format = try #require(session.reasoningFormat)
            #expect(format.opensInPrompt && format.honoursDisabling)

            // Budgeted: the block is closed after 24 reasoning tokens and the model must answer.
            let budgeted = try await session.generate(
                ChatGenerationRequest(
                    messages: Self.question, maxTokens: 64, temperature: 0, thinking: .enabled, thinkingBudget: 24))
            print(
                "[thinking] budgeted reasoning (\(budgeted.reasoningTokens) tokens): \(budgeted.reasoning.debugDescription)"
            )
            print("[thinking] budgeted answer: \(budgeted.text.debugDescription) (\(budgeted.finishReason))")
            #expect(!budgeted.reasoning.isEmpty)
            #expect(budgeted.reasoningTokens >= 24 && budgeted.reasoningTokens <= 24 + 2)
            for tag in ["<think>", "</think>"] {
                #expect(!budgeted.text.contains(tag))
                #expect(!budgeted.reasoning.contains(tag))
            }
            #expect(!budgeted.text.isEmpty)

            // Switched off: no reasoning at all, and the answer comes straight away.
            let direct = try await session.generate(
                ChatGenerationRequest(messages: Self.question, maxTokens: 16, temperature: 0, thinking: .disabled))
            print("[thinking] disabled answer: \(direct.text.debugDescription)")
            #expect(direct.reasoning.isEmpty)
            #expect(direct.reasoningTokens == 0)
            #expect(direct.text.contains("391"))
        }

        @Test func `streamed reasoning and answer never share a piece, and add up to the result`() async throws {
            guard let path = Self.path else { return }
            let session = try await Self.session(path)
            let request = ChatGenerationRequest(
                messages: Self.question, maxTokens: 48, temperature: 0, thinking: .enabled, thinkingBudget: 16)
            var reasoning = ""
            var answer = ""
            var reasoningTokens = 0
            for try await event in session.stream(request) {
                #expect(!event.piece.contains("think>"))
                #expect(!event.reasoning.contains("think>"))
                reasoning += event.reasoning
                answer += event.piece
                if event.isDone { reasoningTokens = event.reasoningTokens }
            }
            let whole = try await session.generate(request)
            #expect(reasoning == whole.reasoning)
            #expect(answer == whole.text)
            #expect(reasoningTokens == whole.reasoningTokens)
        }

        @Test func `a schema constrains the answer and leaves the reasoning free`() async throws {
            guard let path = Self.path else { return }
            let session = try await Self.session(path)
            let schema = #"{"type":"object","properties":{"product":{"type":"integer"}},"required":["product"]}"#
            let result = try await session.generate(
                ChatGenerationRequest(
                    messages: [(role: "user", content: "Compute 17 * 23 and return it as JSON.")], maxTokens: 96,
                    temperature: 0, jsonSchema: schema, thinking: .enabled, thinkingBudget: 32))
            print("[thinking] schema reasoning: \(result.reasoning.debugDescription)")
            print("[thinking] schema answer: \(result.text.debugDescription)")
            #expect(!result.reasoning.isEmpty)
            #expect(!result.reasoning.hasPrefix("{"))
            let object = try JSONSerialization.jsonObject(with: Data(result.text.utf8)) as? [String: Any]
            #expect(object?["product"] != nil, "the answer is not the schema's object: \(result.text)")
        }
    }
}
