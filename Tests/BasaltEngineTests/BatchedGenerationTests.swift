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

    @Test(arguments: [0, 1])
    func `concurrent streamGenerate calls coalesce into weight-sharing waves and match sequential output`(
        index: Int
    ) async throws {
        let (label, path) = Self.models[index]
        guard FileManager.default.fileExists(atPath: path) else { return }

        let session = try await BasaltEngineSession(
            modelPath: path, contextCapacity: 512, slotCount: 3, acceleratorMode: .metal)
        let requests: [ChatGenerationRequest] = [
            ChatGenerationRequest(
                messages: [(role: "user", content: "Name the capital of France in one word.")],
                maxTokens: 16, temperature: 0, speculate: false, thinking: .disabled),
            ChatGenerationRequest(
                messages: [(role: "user", content: "List the first four prime numbers.")],
                maxTokens: 18, temperature: 0, speculate: false, thinking: .disabled),
            ChatGenerationRequest(
                messages: [(role: "user", content: "What color is a clear daytime sky?")],
                maxTokens: 16, temperature: 0, speculate: false, thinking: .disabled)
        ]

        var sequential: [String] = []
        for req in requests { sequential.append(try await session.generate(req).text) }
        let wavesBefore = await session.telemetry().batchedWavesTotal

        var concurrent = [String](repeating: "", count: requests.count)
        try await withThrowingTaskGroup(of: (Int, String).self) { group in
            for (i, req) in requests.enumerated() {
                group.addTask {
                    let result = try await session.generate(req)
                    return (i, result.text)
                }
            }
            for try await (i, text) in group { concurrent[i] = text }
        }
        let telemetry = await session.telemetry()
        let waves = telemetry.batchedWavesTotal - wavesBefore
        print("[live-batch] \(label): batchedWaves=\(waves) activeSlots=\(telemetry.activeSlots)")
        #expect(waves > 0, "\(label): concurrent requests should coalesce into weight-sharing waves")
        #expect(telemetry.activeSlots == 0)
        for i in requests.indices {
            #expect(concurrent[i] == sequential[i], "\(label)[\(i)] diverged under live batching")
        }
    }

    @Test func `concurrent grammar-constrained streams coalesce into weight-sharing waves and obey constraints`()
        async throws
    {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(
            modelPath: path, contextCapacity: 512, slotCount: 4, acceleratorMode: .metal)
        let schema = #"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#
        let reqs: [ChatGenerationRequest] = [
            ChatGenerationRequest(
                messages: [(role: "user", content: "Is Paris in France?")],
                maxTokens: 16, temperature: 0, regexPattern: #"(yes|no)"#),
            ChatGenerationRequest(
                messages: [(role: "user", content: "Write an ISO date.")],
                maxTokens: 16, temperature: 0, regexPattern: #"\d{4}-\d{2}-\d{2}"#),
            ChatGenerationRequest(
                messages: [(role: "user", content: "Return ok true.")],
                maxTokens: 20, temperature: 0, jsonSchema: schema)
        ]
        var outputs = [String](repeating: "", count: reqs.count)
        let wavesBefore = await session.telemetry().batchedWavesTotal
        try await withThrowingTaskGroup(of: (Int, String).self) { group in
            for (i, req) in reqs.enumerated() {
                group.addTask { (i, try await session.generate(req).text) }
            }
            for try await (i, text) in group { outputs[i] = text }
        }
        let waves = await session.telemetry().batchedWavesTotal - wavesBefore
        #expect(waves > 0)
        #expect(outputs[0] == "yes" || outputs[0] == "no")
        #expect(outputs[1].split(separator: "-").count == 3)
        let parsed = try JSONSerialization.jsonObject(with: Data(outputs[2].utf8)) as? [String: Any]
        #expect(parsed?["ok"] is Bool)
    }
}
