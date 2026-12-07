import Testing

@testable import BasaltCore

/// The three conventions every reasoning family here follows, as their templates spell them.
private enum Templates {
    /// Qwen3.5 / Ornith-1.5: the prompt opens the block, `enable_thinking=false` prefills an empty one.
    static let opensAndHonours = #"""
        {%- for message in messages %}{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}{%- endfor %}
        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
            {%- if enable_thinking is defined and enable_thinking is false %}
                {{- '<think>\n\n</think>\n\n' }}
            {%- else %}
                {{- '<think>\n' }}
            {%- endif %}
        {%- endif %}
        """#

    /// Qwen3: the model opens the block itself; only the switched-off form is prefilled.
    static let honoursOnly = #"""
        {%- if '</think>' in content %}{%- set content = content.split('</think>')[-1] %}{%- endif %}
        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
            {%- if enable_thinking is defined and enable_thinking is false %}
                {{- '<think>\n\n</think>\n\n' }}
            {%- endif %}
        {%- endif %}
        """#

    /// DeepSeek-R1 distills: the prompt opens the block and nothing switches it off.
    static let opensOnly = #"""
        {% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}
        {% if add_generation_prompt %}{{'<｜Assistant｜><think>\n'}}{% endif %}
        """#

    /// Qwen2.5: no reasoning at all.
    static let plain = #"""
        {%- for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{%- endfor %}
        {%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}
        """#
}

@Suite("Reasoning format, splitter and prompt")
struct ReasoningTests {
    private static func noTokens(_: String) -> Bool { false }

    @Test func `each family's convention is read off its template`() throws {
        let qwen35 = try #require(
            ReasoningFormat.detect(chatTemplate: Templates.opensAndHonours, hasToken: Self.noTokens))
        #expect(qwen35.opensInPrompt && qwen35.honoursDisabling)
        let qwen3 = try #require(ReasoningFormat.detect(chatTemplate: Templates.honoursOnly, hasToken: Self.noTokens))
        #expect(!qwen3.opensInPrompt && qwen3.honoursDisabling)
        let r1 = try #require(ReasoningFormat.detect(chatTemplate: Templates.opensOnly, hasToken: Self.noTokens))
        #expect(r1.opensInPrompt && !r1.honoursDisabling)
        #expect(ReasoningFormat.detect(chatTemplate: Templates.plain, hasToken: { _ in true }) == nil)
    }

    @Test func `without a template the vocabulary decides`() throws {
        let tagged = try #require(ReasoningFormat.detect(chatTemplate: nil, hasToken: { $0.contains("think") }))
        #expect(!tagged.opensInPrompt && !tagged.honoursDisabling)
        #expect(ReasoningFormat.detect(chatTemplate: nil, hasToken: Self.noTokens) == nil)
    }

    @Test func `the generation prompt ends where thinking wants the model to start`() {
        let opens = ReasoningFormat(opensInPrompt: true, honoursDisabling: true)
        let leaves = ReasoningFormat(opensInPrompt: false, honoursDisabling: true)
        #expect(opens.generationPrompt(thinking: true) == "<think>\n")
        #expect(leaves.generationPrompt(thinking: true) == "")
        #expect(opens.generationPrompt(thinking: false) == "<think>\n\n</think>\n\n")
        #expect(leaves.generationPrompt(thinking: false) == "<think>\n\n</think>\n\n")
    }

    @Test func `a past turn is rendered as the template renders it`() {
        let opens = ReasoningFormat(opensInPrompt: true, honoursDisabling: true)
        let leaves = ReasoningFormat(opensInPrompt: false, honoursDisabling: true)
        #expect(opens.historyContent("The answer.") == "<think>\n\n</think>\n\nThe answer.")
        #expect(
            opens.historyContent("<think>\nWeigh it.\n</think>\n\nThe answer.")
                == "<think>\nWeigh it.\n</think>\n\nThe answer.")
        #expect(leaves.historyContent("<think>\nWeigh it.\n</think>\n\nThe answer.") == "The answer.")
        #expect(leaves.historyContent("  The answer.\n") == "The answer.")
    }

    // MARK: - Splitter

    private static let format = ReasoningFormat(opensInPrompt: true, honoursDisabling: true)

    private static func split(_ text: String, inside: Bool) -> ReasoningSplitter.Delta {
        ReasoningSplitter.split(text, format: format, startsInsideReasoning: inside)
    }

    @Test func `a prefilled block's output has no opening tag`() {
        let delta = Self.split("Let me think.\nStill thinking.\n</think>\n\nThe answer.", inside: true)
        #expect(delta.reasoning == "Let me think.\nStill thinking.")
        #expect(delta.content == "The answer.")
    }

    @Test func `a model that opens the block itself is split the same way`() {
        let delta = Self.split("  \n<think>\nWeigh it.\n</think>\n\nThe answer.", inside: false)
        #expect(delta.reasoning == "Weigh it.")
        #expect(delta.content == "The answer.")
    }

    @Test func `an answer with no block, or a tag after text, is all answer`() {
        #expect(Self.split("Hello <think>there</think>", inside: false).content == "Hello <think>there</think>")
        #expect(Self.split("<div>x</div>", inside: false) == .init(content: "<div>x</div>"))
        #expect(Self.split("", inside: false).isEmpty)
    }

    @Test func `an unclosed block keeps what it said, a half-written tag included`() {
        #expect(Self.split("\nabc\n\n", inside: true) == .init(reasoning: "abc"))
        #expect(Self.split("abc</th", inside: true) == .init(reasoning: "abc</th"))
        #expect(Self.split("<thi", inside: false) == .init(content: "<thi"))
    }

    /// The property the streaming engine relies on: no split point changes the result.
    @Test(arguments: [
        ("Plan it.\n\n</think>\n\nThe answer.\n", true),
        ("\n<think>\nPlan\n\n it.</think>Done", false),
        ("</think>Only an answer.", true),
        ("Answer without a block, then </think>", false)
    ])
    func `feeding in pieces releases exactly what feeding at once does`(text: String, inside: Bool) {
        let whole = Self.split(text, inside: inside)
        let characters = Array(text)
        for cut in 0 ... characters.count {
            var splitter = ReasoningSplitter(format: Self.format, startsInsideReasoning: inside)
            var reasoning = ""
            var content = ""
            for piece in [String(characters[..<cut]), String(characters[cut...])] {
                let delta = splitter.feed(piece)
                reasoning += delta.reasoning
                content += delta.content
            }
            let tail = splitter.finish()
            #expect(reasoning + tail.reasoning == whole.reasoning, "cut at \(cut)")
            #expect(content + tail.content == whole.content, "cut at \(cut)")
        }
        var byCharacter = ReasoningSplitter(format: Self.format, startsInsideReasoning: inside)
        var reasoning = ""
        var content = ""
        for character in characters {
            let delta = byCharacter.feed(String(character))
            reasoning += delta.reasoning
            content += delta.content
        }
        let tail = byCharacter.finish()
        #expect(reasoning + tail.reasoning == whole.reasoning)
        #expect(content + tail.content == whole.content)
    }

    @Test func `the phase says whether the next token is reasoning`() {
        var splitter = ReasoningSplitter(format: Self.format, startsInsideReasoning: false)
        #expect(splitter.phase == .awaitingOpen)
        _ = splitter.feed("<think>")
        #expect(splitter.phase == .reasoning)
        _ = splitter.feed("x</think>")
        #expect(splitter.phase == .answering)
    }

    // MARK: - Prompt tokens

    /// A byte-level vocabulary with no merges: every byte its own token, plus the chat and reasoning tags.
    private static func tokenizer() -> GGUFTokenizer {
        var printable = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var codepoints = printable
        var extra = 0
        for byte in 0 ..< 256 where !printable.contains(byte) {
            printable.append(byte)
            codepoints.append(256 + extra)
            extra += 1
        }
        let bytes = codepoints.compactMap { Unicode.Scalar($0).map { String(Character($0)) } }
        let tags = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        return GGUFTokenizer(
            tokens: bytes + tags, mergeRanks: [:], isByteLevel: true, addSpacePrefix: false,
            addBOSToken: false, bosToken: nil, eosToken: bytes.count + 1, extraStopTokens: [])
    }

    @Test func `a tag in the text is its own token, not three`() throws {
        let tokenizer = Self.tokenizer()
        let think = try #require(tokenizer.tokenID(for: "<think>"))
        let close = try #require(tokenizer.tokenID(for: "</think>"))
        let tags = ["<think>", "</think>"]
        #expect(
            tokenizer.encode("<think>\nhi</think>x", mappingAddedTokens: tags)
                == [think] + tokenizer.encode("\nhi") + [close] + tokenizer.encode("x"))
        #expect(tokenizer.encode("plain", mappingAddedTokens: tags) == tokenizer.encode("plain"))
        #expect(tokenizer.encode("<think>", mappingAddedTokens: []) != [think])
    }

    @Test func `the prompt ends inside the block, after an empty one, or as before`() throws {
        let tokenizer = Self.tokenizer()
        let format = ReasoningFormat(opensInPrompt: true, honoursDisabling: true)
        let messages: [(role: String, content: String)] = [("user", "Hi")]
        let plain = tokenizer.formatChat(messages)
        let think = try #require(tokenizer.tokenID(for: "<think>"))
        let close = try #require(tokenizer.tokenID(for: "</think>"))
        #expect(
            tokenizer.formatChat(messages, reasoning: format, thinking: true)
                == plain + [think] + tokenizer.encode("\n"))
        #expect(
            tokenizer.formatChat(messages, reasoning: format, thinking: false)
                == plain + [think] + tokenizer.encode("\n\n") + [close] + tokenizer.encode("\n\n"))
        #expect(tokenizer.formatChat(messages, reasoning: nil, thinking: true) == plain)
    }

    @Test func `a past answer gets the block its template gives it`() throws {
        let tokenizer = Self.tokenizer()
        let format = ReasoningFormat(opensInPrompt: true, honoursDisabling: true)
        let messages: [(role: String, content: String)] = [
            ("user", "Hi"), ("assistant", "Hello."), ("user", "Again")
        ]
        let rendered: [(role: String, content: String)] = [
            ("user", "Hi"), ("assistant", "<think>\n\n</think>\n\nHello."), ("user", "Again")
        ]
        let expected =
            tokenizer.formatChat(rendered, mappingAddedTokens: format.tags)
            + tokenizer.encode(format.generationPrompt(thinking: true), mappingAddedTokens: format.tags)
        #expect(tokenizer.formatChat(messages, reasoning: format, thinking: true) == expected)
        // A continued final message is the caller's text, left as given and not followed by a prompt.
        let continued = tokenizer.formatChat(
            messages + [("assistant", "Part")], continueFinalMessage: true, reasoning: format, thinking: true)
        #expect(continued.suffix(tokenizer.encode("assistant\nPart").count) == tokenizer.encode("assistant\nPart")[...])
    }
}
