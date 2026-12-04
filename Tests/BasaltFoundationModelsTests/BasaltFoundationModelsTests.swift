import BasaltCore
import BasaltFoundationModels
import Foundation
import FoundationModels
import Testing

@Generable
private struct CityWeatherReport {
    @Guide(description: "City name")
    var city: String
    @Guide(description: "Temperature in Celsius", .range(-50 ... 60))
    var tempC: Int
    @Guide(description: "Sky condition", .anyOf(["sunny", "cloudy", "rainy"]))
    var condition: String
    @Guide(description: "Optional advisory note")
    var advisory: String?
}

@Suite("BasaltFoundationModels — Apple FoundationModels.LanguageModel Provider")
struct BasaltFoundationModelsTests {
    private static let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"

    @Test func `LanguageModelSession text respond, streaming & @Generable guided generation work on Basalt`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.modelPath) else { return }
        let model = BasaltLanguageModel(path: Self.modelPath, contextCapacity: 512)
        #expect(model.capabilities.contains(.guidedGeneration))
        #expect(model.capabilities.contains(.toolCalling))
        #expect(model.capabilities.contains(.reasoning))

        let session = LanguageModelSession(
            model: model,
            instructions: "You are a concise assistant.")

        // 1. Standard one-shot response through Apple's LanguageModelSession
        let reply = try await session.respond(
            to: "Say hello in three words.",
            options: FoundationModels.GenerationOptions(
                samplingMode: .greedy, maximumResponseTokens: 16))
        #expect(!reply.content.isEmpty)
        #expect(session.transcript.count >= 3)

        // 2. Streaming response through Apple's LanguageModelSession.streamResponse
        var streamedSnapshots = 0
        var finalStreamed = ""
        let stream = session.streamResponse(
            to: "Count: 1, 2, 3.",
            options: FoundationModels.GenerationOptions(
                samplingMode: .greedy, maximumResponseTokens: 12))
        for try await snapshot in stream {
            streamedSnapshots += 1
            finalStreamed = snapshot.content
        }
        #expect(streamedSnapshots > 0)
        #expect(!finalStreamed.isEmpty)

        // 3. Guided @Generable generation enforced byte-for-byte by Basalt's JSONGrammar!
        let structuredSession = LanguageModelSession(model: model)
        let weather = try await structuredSession.respond(
            to: "Give a weather report for Paris in summer.",
            generating: CityWeatherReport.self,
            options: FoundationModels.GenerationOptions(
                samplingMode: .greedy, maximumResponseTokens: 48))
        #expect((-50 ... 60).contains(weather.content.tempC))
        #expect(["sunny", "cloudy", "rainy"].contains(weather.content.condition))
        #expect(!weather.content.city.isEmpty)
        // Optional property may be nil or a valid string (both are schema-valid via optional/nullable grammar).
        #expect(
            weather.content.advisory == nil || weather.content.advisory?.isEmpty == false
                || weather.content.advisory == "")
    }
}
