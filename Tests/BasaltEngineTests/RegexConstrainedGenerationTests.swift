import Foundation
import Testing

@testable import BasaltEngine

/// End-to-end regex-constrained generation through `BasaltEngineSession` (`RegexGrammar(pattern:)`).
@Suite("Regex-constrained generation", .serialized)
struct RegexConstrainedGenerationTests {
    @Test func `guided regex forces SmolLM2 output to match exact date and enum patterns`() async throws {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(
            modelPath: path, contextCapacity: 256, slotCount: 1, acceleratorMode: .metal)

        let enumReply = try await session.generate(
            ChatGenerationRequest(
                messages: [(role: "user", content: "Is Paris in France?")],
                maxTokens: 16, temperature: 0, regexPattern: #"(yes|no)"#))
        #expect(enumReply.text == "yes" || enumReply.text == "no", "got \(enumReply.text.debugDescription)")

        let dateReply = try await session.generate(
            ChatGenerationRequest(
                messages: [(role: "user", content: "Write today's date in ISO format.")],
                maxTokens: 20, temperature: 0, regexPattern: #"\d{4}-\d{2}-\d{2}"#))
        let parts = dateReply.text.split(separator: "-")
        #expect(
            parts.count == 3 && parts[0].count == 4 && parts[1].count == 2 && parts[2].count == 2
                && parts.allSatisfy { $0.allSatisfy(\.isNumber) },
            "expected YYYY-MM-DD, got \(dateReply.text.debugDescription)")
    }
}
