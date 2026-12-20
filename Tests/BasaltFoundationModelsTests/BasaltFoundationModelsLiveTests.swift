#if canImport(FoundationModels, _version: 2)
    import BasaltFoundationModels
    import Foundation
    import FoundationModels
    import Synchronization
    import Testing

    @available(macOS 27.0, *)
    @Generable
    private struct Product {
        @Guide(description: "The product of the two numbers")
        var value: Int
    }

    /// What a tool was called with, shared between the tool and the test.
    private final class CallLog: Sendable {
        let calls = Mutex<[String]>([])
    }

    /// A FoundationModels tool recording what it was called with.
    @available(macOS 27.0, *)
    private struct GetWeather: Tool {
        let name = "get_weather"
        let description = "Weather forecast for a city."
        let log: CallLog

        @Generable
        struct Arguments {
            @Guide(description: "City name")
            var city: String
            @Guide(description: "Days ahead, from 1 to 7")
            var days: Int
        }

        func call(arguments: Arguments) async throws -> String {
            log.calls.withLock { $0.append("\(arguments.city):\(arguments.days)") }
            return "Day 1: sunny, 24°C. Day 2: rain, 17°C."
        }
    }

    /// The FoundationModels adapter on a reasoning checkpoint with the Qwen3-Coder tool syntax: reasoning streamed into
    /// its own transcript entry, a schema answered without thinking, and a real `Tool` called with typed arguments.
    ///
    /// Opt-in (`BASALT_LIVE=1`): a 9B model, minutes on a base M3.
    @Suite("BasaltFoundationModels on a live reasoning checkpoint", .serialized)
    struct BasaltFoundationModelsLiveTests {
        static var path: String? {
            guard ProcessInfo.processInfo.environment["BASALT_LIVE"] != nil else { return nil }
            return [
                "/tmp/basalt-models/Ornith-1.5-9B-Q4_K_M.gguf", "/tmp/basalt-models/Ornith-1.5-9B-Q5_K_M.gguf"
            ]
            .first { FileManager.default.fileExists(atPath: $0) }
        }

        @Test func `reasoning, a schema and a tool call through LanguageModelSession`() async throws {
            guard #available(macOS 27.0, *), let path = Self.path else { return }
            let model = BasaltLanguageModel(path: path, contextCapacity: 2048)

            // Reasoning lands in a reasoning entry; the response carries the answer only.
            let session = LanguageModelSession(model: model)
            let reply = try await session.respond(
                to: "What is 17 * 23? Reply with only the number.",
                options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 200))
            let reasoning = session.transcript.compactMap { entry -> String? in
                guard case .reasoning(let reasoning) = entry else { return nil }
                return reasoning.segments
                    .compactMap { segment in
                        if case .text(let text) = segment { text.content } else { nil }
                    }
                    .joined()
            }
            print("[fm] reasoning: \(reasoning) answer: \(reply.content.debugDescription)")
            #expect(reply.content.contains("391"))
            #expect(!reply.content.contains("think>"))
            #expect(!reasoning.joined().isEmpty)

            // A schema with thinking on: reasons first into a reasoning entry, then answers matching the schema.
            let structuredSession = LanguageModelSession(model: model)
            let structured = try await structuredSession.respond(
                to: "Multiply 17 by 23.", generating: Product.self,
                options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 256))
            let structuredReasoning = structuredSession.transcript.contains {
                if case .reasoning = $0 { true } else { false }
            }
            #expect(structuredReasoning)
            #expect(structured.content.value == 391)

            // And with thinking off: schema enforced directly from the first token.
            let directModel = BasaltLanguageModel(
                configuration: .init(modelURL: URL(fileURLWithPath: path), contextCapacity: 2048, thinking: false))
            let direct = try await LanguageModelSession(model: directModel)
                .respond(
                    to: "Multiply 17 by 23.", generating: Product.self,
                    options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 32))
            #expect(direct.content.value == 391)

            // A tool, called in the model's own syntax and answered from its result.
            let log = CallLog()
            let tool = GetWeather(log: log)
            let toolSession = LanguageModelSession(model: model, tools: [tool])
            let forecast = try await toolSession.respond(
                to: "What will the weather be in Paris over the next 2 days?",
                options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 400))
            let calls = log.calls.withLock { $0 }
            print("[fm] tool calls: \(calls) answer: \(forecast.content.debugDescription)")
            #expect(calls == ["Paris:2"])
            #expect(forecast.content.contains("24") && forecast.content.contains("17"))
            // Emoji split across tokens decode whole, not as U+FFFD.
            #expect(!forecast.content.contains("\u{FFFD}"))
        }
    }
#endif
