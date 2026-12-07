import BasaltEngine
import Foundation
import Testing

/// Tool calling on a reasoning checkpoint trained on the Qwen3-Coder syntax, through its own template.
///
/// Opt-in (`BASALT_LIVE=1`), like ``ThinkingLiveTests``. The template renders the tools, so the model sees the
/// tool section and call syntax it was trained on; its call comes back in that syntax and must be read into a
/// typed call. The second turn sends the call and the tool's result back, for the template to render as the
/// model's own history.
extension LiveReasoningCheckpoint {
    @Suite("Tool calls on a live reasoning checkpoint")
    struct ToolCallLiveTests {
        static let weather = ToolDefinitionWire(
            function: .init(
                name: "get_weather", description: "Weather forecast for a city.",
                parameters: .object([
                    "type": .string("object"),
                    "properties": .object([
                        "city": .object(["type": .string("string")]),
                        "days": .object(["type": .string("integer"), "description": .string("Days ahead, 1-7.")])
                    ]),
                    "required": .array([.string("city"), .string("days")])
                ])))

        @Test func `a call in the model's own syntax comes back typed, and its result is answered`() async throws {
            guard let path = LiveReasoningCheckpoint.path else { return }
            let session = try await BasaltEngineSession(
                modelPath: path, contextCapacity: 2048, slotCount: 1, acceleratorMode: .metal)
            let question = BasaltEngineSession.Turn(
                role: "user", content: "What will the weather be in Paris over the next 2 days?")
            let first = try await session.generate(
                ChatGenerationRequest(
                    turns: [question], maxTokens: 160, temperature: 0, tools: [Self.weather], thinking: .enabled,
                    thinkingBudget: 48))
            print("[tools] reasoning: \(first.reasoning.debugDescription)")
            print("[tools] text: \(first.text.debugDescription) finish: \(first.finishReason)")
            print("[tools] calls: \(first.toolCalls.map { "\($0.function.name)(\($0.function.arguments))" })")
            #expect(first.finishReason == "tool_calls")
            let call = try #require(first.toolCalls.first)
            #expect(call.function.name == "get_weather")
            let arguments = try #require(
                try JSONSerialization.jsonObject(with: Data(call.function.arguments.utf8)) as? [String: Any])
            #expect(arguments["city"] as? String == "Paris")
            #expect(arguments["days"] as? Int == 2, "days was not typed as an integer: \(call.function.arguments)")

            let answer = try await session.generate(
                ChatGenerationRequest(
                    turns: [
                        question,
                        .init(role: "assistant", content: first.text, reasoning: first.reasoning, toolCalls: [call]),
                        .init(
                            role: "tool", content: #"{"forecast": ["sunny, 24°C", "rain, 17°C"]}"#, toolCallID: call.id,
                            name: "get_weather")
                    ],
                    maxTokens: 96, temperature: 0, tools: [Self.weather], thinking: .disabled))
            print("[tools] answer: \(answer.text.debugDescription) finish: \(answer.finishReason)")
            #expect(answer.toolCalls.isEmpty)
            #expect(answer.text.contains("24") && answer.text.contains("17"))
        }
    }
}
