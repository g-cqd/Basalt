import BasaltCore
import BasaltEngine
import BasaltFormats
import Foundation
import Testing

extension LiveReasoningCheckpoint {
    /// A rewritten copy of a real checkpoint is the same model: what an edited checkpoint is measured against.
    @Suite("GGUF writer on a live checkpoint")
    struct GGUFWriterLiveTests {
        @Test func `a copy of Ornith writes and answers the same as the original`() async throws {
            guard let path = LiveReasoningCheckpoint.path else { return }
            let copy = FileManager.default.temporaryDirectory.appendingPathComponent(
                "ornith-copy-\(UUID().uuidString).gguf")
            defer { try? FileManager.default.removeItem(at: copy) }
            let clock = ContinuousClock()
            let start = clock.now
            try GGUFWriter.write(copying: URL(fileURLWithPath: path), to: copy)
            print("[writer] wrote \(copy.lastPathComponent) in \(clock.now - start)")

            let request = ChatGenerationRequest(
                messages: [(role: "user", content: "Name three Swift collection types.")], maxTokens: 24,
                temperature: 0, thinking: .disabled)
            var answers: [String] = []
            for model in [path, copy.path] {
                let session = try await BasaltEngineSession(
                    modelPath: model, contextCapacity: 512, slotCount: 1, acceleratorMode: .metal)
                answers.append(try await session.generate(request).text)
            }
            print(
                "[writer] original: \(answers[0].debugDescription)\n[writer] copy:     \(answers[1].debugDescription)")
            #expect(!answers[0].isEmpty)
            #expect(answers[0] == answers[1])
        }
    }
}
