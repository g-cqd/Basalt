import Foundation
import Testing

@testable import BasaltServer

/// Each protocol's thinking parameters, and the shapes thinking adds to its responses, without a model.
///
/// The live behaviour — prefilled blocks, budgets closing them, schemas after reasoning — is held by
/// `ThinkingLiveTests` in the engine; this holds the mapping from wire to engine and back.
@Suite("Thinking parameters and reasoning fields on the wire")
struct BasaltServerThinkingTests {
    private static func chat(_ extra: String) throws -> ChatCompletionRequest {
        let json = #"{"messages":[{"role":"user","content":"hi"}]"# + extra + "}"
        return try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
    }

    @Test func `OpenAI effort, budget and switches map to a mode and a budget`() throws {
        let unset = BasaltHTTPRouter.thinking(of: try Self.chat(""))
        #expect(unset.mode == .automatic && unset.budget == nil)
        let none = BasaltHTTPRouter.thinking(of: try Self.chat(#","reasoning_effort":"none""#))
        #expect(none.mode == .disabled)
        let low = BasaltHTTPRouter.thinking(of: try Self.chat(#","reasoning_effort":"LOW""#))
        #expect(low.mode == .enabled && low.budget == 1024)
        let high = BasaltHTTPRouter.thinking(of: try Self.chat(#","reasoning_effort":"high""#))
        #expect(high.mode == .enabled && high.budget == nil)
        // An explicit budget overrides the effort's; an explicit switch overrides the effort's mode.
        let both = BasaltHTTPRouter.thinking(
            of: try Self.chat(#","reasoning_effort":"medium","thinking_budget":77"#))
        #expect(both.budget == 77)
        let off = BasaltHTTPRouter.thinking(
            of: try Self.chat(#","reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}"#))
        #expect(off.mode == .disabled)
        let top = BasaltHTTPRouter.thinking(of: try Self.chat(#","enable_thinking":true"#))
        #expect(top.mode == .enabled)
        // Legacy completions read the same fields.
        let completion = try JSONDecoder()
            .decode(
                TextCompletionRequest.self, from: Data(#"{"prompt":"p","reasoning_effort":"minimal"}"#.utf8))
        #expect(BasaltHTTPRouter.thinking(of: completion) == (.enabled, 256))
    }

    @Test func `Anthropic and Ollama settings map to a mode and a budget`() throws {
        let enabled = try JSONDecoder()
            .decode(
                AnthropicThinkingWire.self, from: Data(#"{"type":"enabled","budget_tokens":2048}"#.utf8))
        #expect(BasaltHTTPRouter.thinking(of: enabled) == (.enabled, 2048))
        let disabled = try JSONDecoder().decode(AnthropicThinkingWire.self, from: Data(#"{"type":"disabled"}"#.utf8))
        #expect(BasaltHTTPRouter.thinking(of: disabled).mode == .disabled)
        #expect(BasaltHTTPRouter.thinking(of: nil).mode == .automatic)
        #expect(BasaltHTTPRouter.thinking(ollama: true).mode == .enabled)
        #expect(BasaltHTTPRouter.thinking(ollama: false).mode == .disabled)
        #expect(BasaltHTTPRouter.thinking(ollama: nil).mode == .automatic)
    }

    @Test func `a profile decides only what the request left automatic`() {
        let thinking = BasaltModelRegistry.builtInProfiles["thinking"]
        let fast = BasaltModelRegistry.builtInProfiles["fast"]
        #expect(BasaltHTTPRouter.resolve((.automatic, nil), profile: thinking).mode == .enabled)
        #expect(BasaltHTTPRouter.resolve((.automatic, 99), profile: fast) == (.disabled, 99))
        #expect(BasaltHTTPRouter.resolve((.enabled, nil), profile: fast).mode == .enabled)
        #expect(BasaltHTTPRouter.resolve((.automatic, nil), profile: nil).mode == .automatic)
    }

    @Test func `reasoning fields appear only when there is reasoning`() throws {
        func encoded(_ value: some Encodable) throws -> String {
            let encoder = JSONEncoder()
            encoder.outputFormatting = .sortedKeys
            return String(decoding: try encoder.encode(value), as: UTF8.self)
        }
        #expect(
            try encoded(UsageStats(prompt_tokens: 1, completion_tokens: 2, total_tokens: 3)).contains("details")
                == false)
        #expect(
            try encoded(UsageStats(prompt_tokens: 1, completion_tokens: 9, total_tokens: 10, reasoning_tokens: 7))
                .contains(#""completion_tokens_details":{"reasoning_tokens":7}"#))
        #expect(try encoded(ChatDelta(role: nil, content: "a", tool_calls: nil)) == #"{"content":"a"}"#)
        #expect(
            try encoded(ChatDelta(role: nil, content: nil, tool_calls: nil, reasoning_content: "r"))
                == #"{"reasoning_content":"r"}"#)
        #expect(try encoded(OllamaMessage(content: "a")) == #"{"content":"a","role":"assistant"}"#)
        let block = AnthropicContentBlockOut(type: "thinking", thinking: "r", signature: "")
        #expect(try encoded(block) == #"{"signature":"","thinking":"r","type":"thinking"}"#)
    }

    @Test func `a past turn's reasoning is read under either name`() throws {
        let openAI = try JSONDecoder()
            .decode(
                ChatMessage.self, from: Data(#"{"role":"assistant","content":"391","reasoning_content":"r1"}"#.utf8))
        #expect(openAI.reasoning_content == "r1")
        let ollama = try JSONDecoder()
            .decode(
                ChatMessage.self, from: Data(#"{"role":"assistant","content":"391","thinking":"r2"}"#.utf8))
        #expect(ollama.reasoning_content == "r2")
        let anthropic = try JSONDecoder()
            .decode(
                AnthropicContentInput.self,
                from: Data(#"[{"type":"thinking","thinking":"r3"},{"type":"text","text":"391"}]"#.utf8))
        #expect(anthropic.renderedThinking == "r3")
        #expect(anthropic.renderedText == "391")
    }
}
