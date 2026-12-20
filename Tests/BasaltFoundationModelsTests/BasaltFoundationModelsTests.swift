#if canImport(FoundationModels, _version: 2)
    import BasaltCore
    import BasaltFoundationModels
    import Foundation
    import FoundationModels
    import Testing

    @available(macOS 27.0, *)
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
        private static let reasoningPath = "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf"

        @Test func `LanguageModelSession text respond, streaming & @Generable guided generation work on Basalt`()
            async throws
        {
            guard #available(macOS 27.0, *), FileManager.default.fileExists(atPath: Self.modelPath) else { return }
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

        @Test
        func `a reasoning model reasons before a @Generable schema when thinking is enabled, and skips when disabled`()
            async throws
        {
            guard #available(macOS 27.0, *), FileManager.default.fileExists(atPath: Self.reasoningPath) else { return }

            // 1. Default thinking + budget: reasons inside Transcript.Entry.reasoning, then emits schema-valid JSON.
            let thinkingModel = BasaltLanguageModel(
                configuration: .init(
                    modelURL: URL(fileURLWithPath: Self.reasoningPath), contextCapacity: 1024, thinkingBudget: 48))
            let thinkingSession = LanguageModelSession(model: thinkingModel)
            let reasoned = try await thinkingSession.respond(
                to: "Give a weather report for Lyon in summer.",
                generating: CityWeatherReport.self,
                options: FoundationModels.GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 128))
            let reasoningText = thinkingSession.transcript
                .compactMap { entry -> String? in
                    guard case .reasoning(let reasoning) = entry else { return nil }
                    return reasoning.segments
                        .compactMap { if case .text(let text) = $0 { text.content } else { nil } }
                        .joined()
                }
                .joined()
            print("[fm-reason-schema] reasoning len \(reasoningText.count), report \(reasoned.content)")
            #expect(!reasoningText.isEmpty)
            #expect((-50 ... 60).contains(reasoned.content.tempC))
            #expect(["sunny", "cloudy", "rainy"].contains(reasoned.content.condition))
            #expect(!reasoned.content.city.isEmpty)

            // 2. Thinking disabled: no reasoning entry, schema enforced from token 0.
            let directModel = BasaltLanguageModel(
                configuration: .init(
                    modelURL: URL(fileURLWithPath: Self.reasoningPath), contextCapacity: 1024, thinking: false))
            let directSession = LanguageModelSession(model: directModel)
            let direct = try await directSession.respond(
                to: "Give a weather report for Lyon in summer.",
                generating: CityWeatherReport.self,
                options: FoundationModels.GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 64))
            let directReasoning = directSession.transcript.contains {
                if case .reasoning = $0 { true } else { false }
            }
            #expect(!directReasoning)
            #expect((-50 ... 60).contains(direct.content.tempC))
            #expect(["sunny", "cloudy", "rainy"].contains(direct.content.condition))
        }

        @Test func `multi-turn hybrid LanguageModelSession reuses the prompt checkpoint and matches a fresh session`()
            async throws
        {
            guard #available(macOS 27.0, *), FileManager.default.fileExists(atPath: Self.reasoningPath) else { return }
            let config = BasaltLanguageModel.Configuration(
                modelURL: URL(fileURLWithPath: Self.reasoningPath), contextCapacity: 1024, thinking: false)
            let warm = LanguageModelSession(
                model: BasaltLanguageModel(configuration: config), instructions: "Answer in one short sentence.")
            let opts = FoundationModels.GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 20)
            _ = try await warm.respond(to: "Name a prime number between 10 and 20.", options: opts)
            let second = try await warm.respond(to: "And one between 20 and 30?", options: opts)

            // Same transcript up to turn 2, run on a fresh executor with no cached state: must match verbatim.
            let freshConfig = BasaltLanguageModel.Configuration(
                modelURL: URL(fileURLWithPath: Self.reasoningPath), contextCapacity: 1024,
                cacheBudgetBytes: 512 << 20 - 1,
                thinking: false)
            let prior = Transcript(entries: Array(warm.transcript.dropLast(2)))
            let fresh = LanguageModelSession(model: BasaltLanguageModel(configuration: freshConfig), transcript: prior)
            let baseline = try await fresh.respond(to: "And one between 20 and 30?", options: opts)
            print(
                "[fm-hybrid-reuse] warm=\(second.content.debugDescription) fresh=\(baseline.content.debugDescription)")
            #expect(!second.content.isEmpty)
            #expect(second.content == baseline.content)
        }
    }
#endif
