import AemiJSONCore
import AemiMCP
import BasaltEngine
import Foundation
import Testing

@testable import BasaltServer

/// Every protocol reaches the engine through the same controls and the same defaults: a field a protocol has a name for
/// arrives with the value sent, whichever endpoint it was sent to.
@Suite("Generation controls across protocols")
struct GenerationControlsTests {
    private static func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder().decode(type, from: Data(json.utf8))
    }

    /// The controls every OpenAI-named field below sets.
    static let sampling = """
        "max_tokens":77,"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"typical_p":0.95,"top_n_sigma":1.5,\
        "presence_penalty":0.1,"frequency_penalty":0.2,"repetition_penalty":1.1,"dry_multiplier":0.8,"dry_base":1.5,\
        "dry_allowed_length":3,"seed":42,"logit_bias":{"11":-5}
        """
    static let tool =
        #"{"type":"function","function":{"name":"lookup","description":"Find","parameters":{"type":"object"}}}"#
    static let schema = #"{"type":"object"}"#

    static let expected = GenerationControls(
        maxTokens: 77, temperature: 0.7, topP: 0.9, topK: 40, minP: 0.05, typicalP: 0.95, topNSigma: 1.5,
        presencePenalty: 0.1, frequencyPenalty: 0.2, repetitionPenalty: 1.1, dryMultiplier: 0.8, dryBase: 1.5,
        dryAllowedLength: 3, seed: 42, stop: ["END"], logitBias: ["11": -5], jsonSchema: schema,
        tools: [
            ToolDefinitionWire(
                function: .init(name: "lookup", description: "Find", parameters: .object(["type": .string("object")])))
        ])

    @Test func `OpenAI chat carries every control`() throws {
        let request = try Self.decode(
            ChatCompletionRequest.self,
            #"{"messages":[{"role":"user","content":"hi"}],"# + Self.sampling
                + #","stop":"END","response_format":{"type":"json_schema","json_schema":{"schema":"# + Self.schema
                + #"}},"tools":["# + Self.tool + "]}")
        #expect(GenerationControls(request) == Self.expected)
    }

    @Test func `legacy completions carry every control but tools`() throws {
        let request = try Self.decode(
            TextCompletionRequest.self,
            #"{"prompt":"hi","# + Self.sampling + #","stop":["END"],"response_format":{"type":"json_schema","#
                + #""json_schema":{"schema":"# + Self.schema + "}}}")
        var expected = Self.expected
        expected.tools = []
        #expect(GenerationControls(request) == expected)
    }

    @Test func `Anthropic carries every control, its tools and its output format`() throws {
        let request = try Self.decode(
            AnthropicMessagesRequest.self,
            #"{"messages":[{"role":"user","content":"hi"}],"# + Self.sampling
                + #","stop_sequences":["END"],"output_format":{"type":"json_schema","schema":"# + Self.schema
                + #"},"tools":[{"name":"lookup","description":"Find","input_schema":{"type":"object"}}]}"#)
        #expect(GenerationControls(request) == Self.expected)
    }

    @Test func `Ollama carries the controls it has names for, its format and its tools`() throws {
        let request = try Self.decode(
            OllamaChatRequest.self,
            #"{"messages":[{"role":"user","content":"hi"}],"options":{"num_predict":77,"temperature":0.7,"#
                + #""top_p":0.9,"top_k":40,"min_p":0.05,"typical_p":0.95,"presence_penalty":0.1,"#
                + #""frequency_penalty":0.2,"repeat_penalty":1.1,"seed":42,"stop":["END"]},"format":"# + Self.schema
                + #","tools":["# + Self.tool + "]}")
        let controls = GenerationControls(ollama: request.options, format: request.format, tools: request.tools)
        var expected = Self.expected
        (expected.topNSigma, expected.dryMultiplier, expected.dryBase, expected.dryAllowedLength) = (nil, nil, nil, nil)
        expected.logitBias = nil
        #expect(controls == expected)
    }

    @Test func `Ollama's unlimited budget takes the default, and "json" asks for an object`() throws {
        let request = try Self.decode(
            OllamaGenerateRequest.self, #"{"prompt":"hi","options":{"num_predict":-1},"format":"json"}"#)
        let controls = GenerationControls(ollama: request.options, format: request.format)
        #expect(controls.maxTokens == nil)
        #expect(controls.jsonSchema == #"{"type":"object","additionalProperties":true}"#)
    }

    @Test func `log-probabilities: chat's switch and count, legacy completions' count, at most 20`() throws {
        let chat = try Self.decode(
            ChatCompletionRequest.self,
            #"{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":5}"#)
        #expect(GenerationControls(chat).logprobs == 5)
        let off = try Self.decode(
            ChatCompletionRequest.self, #"{"messages":[{"role":"user","content":"hi"}],"top_logprobs":5}"#)
        #expect(GenerationControls(off).logprobs == nil)
        let legacy = try Self.decode(TextCompletionRequest.self, #"{"prompt":"hi","logprobs":50}"#)
        #expect(GenerationControls(legacy).logprobs == 20)
    }

    @Test func `Ollama returns a tool call's arguments as an object`() throws {
        let message = OllamaMessage(
            content: "",
            toolCalls: [ToolCallWire(id: "c1", function: ToolFunctionWire(name: "lookup", arguments: #"{"q":"x"}"#))])
        let call = try #require(message.tool_calls?.first)
        #expect(call.function.name == "lookup")
        #expect(call.function.arguments == .object(["q": .string("x")]))
    }

    @Test func `an Ollama history with a tool call decodes, its arguments kept as JSON text`() throws {
        let request = try Self.decode(
            OllamaChatRequest.self,
            #"{"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":"","#
                + #""tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Lyon"}}}]},"#
                + #"{"role":"tool","content":"Sunny"}]}"#)
        let call = try #require(request.messages[1].tool_calls?.first)
        #expect(call.function.name == "get_weather" && call.type == "function" && call.id.isEmpty)
        #expect(call.function.arguments == #"{"city":"Lyon"}"#)
        let openAI = try Self.decode(
            ChatCompletionRequest.self,
            #"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","#
                + #""function":{"name":"f","arguments":"{\"a\":1}"}}]}]}"#)
        #expect(openAI.messages[0].tool_calls?.first?.function.arguments == #"{"a":1}"#)
        #expect(openAI.messages[0].tool_calls?.first?.id == "c1")
    }

    @Test func `Anthropic tool use and tool results become tool calls and tool turns`() throws {
        let request = try Self.decode(
            AnthropicMessagesRequest.self,
            #"{"max_tokens":10,"messages":[{"role":"user","content":"Find x"},"#
                + #"{"role":"assistant","content":[{"type":"text","text":"Looking."},"#
                + #"{"type":"tool_use","id":"t1","name":"lookup","input":{"q":"x"}}]},"#
                + #"{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"found"},"#
                + #"{"type":"text","text":"Thanks"}]}]}"#)
        let turns = request.messages.flatMap(BasaltHTTPRouter.anthropicTurns)
        #expect(turns.map(\.role) == ["user", "assistant", "tool", "user"])
        #expect(turns[1].content == "Looking.")
        #expect(turns[1].toolCalls.map(\.function.name) == ["lookup"])
        #expect(turns[1].toolCalls.first?.function.arguments == #"{"q":"x"}"#)
        #expect(turns[2].toolCallID == "t1" && turns[2].content == "found")
        #expect(turns[3].content == "Thanks")
    }

    @Test func `MCP carries the controls it names, and thinking`() async throws {
        let json =
            #"{"prompt":"hi","max_tokens":77,"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"#
            + #""presence_penalty":0.1,"frequency_penalty":0.2,"repetition_penalty":1.1,"seed":42,"stop":["END"],"#
            + #""json_schema":"{\"type\":\"object\"}","thinking":"off"}"#
        let arguments = try MCPToolArguments(try AemiJSON.parse(Array(json.utf8)).root)
        guard let session = try await Self.session() else { return }
        let request = try BasaltMCPServerFactory.generationRequest(arguments, session: session)
        #expect(request.maxTokens == 77 && request.temperature == 0.7 && request.topP == 0.9 && request.topK == 40)
        #expect(request.minP == 0.05 && request.presencePenalty == 0.1 && request.frequencyPenalty == 0.2)
        #expect(request.repetitionPenalty == 1.1 && request.seed == 42 && request.stopStrings == ["END"])
        #expect(request.jsonSchema == Self.schema && request.thinking == .disabled)
    }

    @Test func `defaults are the same for every protocol, and a raw prompt keeps its own`() async throws {
        guard let session = try await Self.session() else { return }
        let plain = BasaltHTTPRouter.makeGenerationRequest(
            .turns([.init(role: "user", content: "hi")]), controls: GenerationControls(),
            thinking: (.automatic, nil), session: session, profile: nil)
        #expect(plain.maxTokens == BasaltHTTPRouter.fallbackMaxTokens)
        #expect(plain.temperature == 0 && plain.repetitionPenalty == 1 && plain.dryBase == 1.75)
        #expect(plain.dryAllowedLength == 2 && plain.presencePenalty == 0 && plain.logitBias.isEmpty)
        let raw = BasaltHTTPRouter.makeGenerationRequest(
            .raw("hi"), controls: GenerationControls(), thinking: (.automatic, nil), session: session, profile: nil)
        #expect(raw.rawPrompt == "hi" && raw.turns.isEmpty && raw.maxTokens == BasaltHTTPRouter.fallbackMaxTokens)
    }

    /// A small checkpoint, for the defaults a session supplies; `nil` without it, and the test returns early.
    private static func session() async throws -> BasaltEngineSession? {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        return try await BasaltEngineSession(modelPath: path, contextCapacity: 256, slotCount: 1)
    }
}
