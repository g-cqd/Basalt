import BasaltCore
import Foundation
import Testing

@testable import BasaltEngine

/// Multi-request weight-sharing batch generation (`BasaltEngineSession.generateBatch`) and `BatchedDecodeScheduler`:
/// verifies exact output parity with independent sequential `generate`, stop strings, logprobs, and both dense and
/// hybrid models.
@Suite("Engine weight-sharing batch generation", .serialized)
struct BatchedGenerationTests {
    static let models: [(name: String, path: String)] = [
        ("dense", "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"),
        ("hybrid", "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf")
    ]

    @Test(arguments: [0, 1])
    func `generateBatch matches independent generate calls across three diverse prompts`(index: Int) async throws {
        let (label, path) = Self.models[index]
        guard FileManager.default.fileExists(atPath: path) else { return }

        let session = try await BasaltEngineSession(
            modelPath: path, contextCapacity: 512, slotCount: 3, acceleratorMode: .metal)
        let requests: [ChatGenerationRequest] = [
            ChatGenerationRequest(
                messages: [(role: "user", content: "Name the capital of France in one word.")],
                maxTokens: 16, temperature: 0, thinking: .disabled, logprobs: 2),
            ChatGenerationRequest(
                messages: [(role: "user", content: "List the first four prime numbers.")],
                maxTokens: 20, temperature: 0, thinking: .disabled),
            ChatGenerationRequest(
                messages: [(role: "user", content: "Count from 1 to 5 separated by commas.")],
                maxTokens: 16, temperature: 0, stopStrings: ["4"], thinking: .disabled)
        ]

        var sequential: [BasaltEngineSession.GenerationResult] = []
        for req in requests { sequential.append(try await session.generate(req)) }

        let batched = try await session.generateBatch(requests)
        #expect(batched.count == requests.count)
        for i in requests.indices {
            print("[batch-engine] \(label)[\(i)]: \(batched[i].text.debugDescription)")
            #expect(batched[i].text == sequential[i].text, "\(label)[\(i)] diverged")
        }
        #expect(batched[0].logprobs.count == batched[0].completionTokens)
        #expect(batched[0].logprobs.allSatisfy { $0.top.count == 2 && abs($0.logprob - $0.top[0].logprob) < 1e-4 })
        #expect(!batched[2].text.contains("4"))
    }
}
