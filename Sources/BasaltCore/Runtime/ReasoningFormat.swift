import Foundation

/// How a checkpoint marks the reasoning it writes before its answer, read off its own chat template.
///
/// Every reasoning family this engine loads wraps its thinking in `<think>…</think>`. Their templates
/// differ in two ways, and each changes what the engine has to do:
///
/// - **Whether the generation prompt opens the block.** Qwen3.5, Ornith and the DeepSeek-R1 distills end
///   the prompt with `<think>\n`, so the model's first token is already reasoning and its output never
///   contains the opening tag. Qwen3 leaves the prompt at the assistant header and the model writes
///   `<think>` itself. A prompt built without the prefill is not one the first kind was trained on.
/// - **Whether thinking can be switched off.** Templates that read `enable_thinking` prefill an empty
///   block, `<think>\n\n</think>\n\n`, which the model was trained to read as "answer directly".
///
/// `BasaltText`'s `ModelPromptFormat` learns both by rendering the template — the exact text it appends
/// after the assistant header with thinking on and off — and builds the format with
/// ``init(openTag:closeTag:enabledPrompt:disabledPrompt:honoursDisabling:)``. ``detect(chatTemplate:hasToken:)``
/// is the fallback for a template the Jinja engine cannot run: it reads the generation-prompt branch's
/// string literals, which every family here spells out, but cannot follow a template that computes them.
public struct ReasoningFormat: Sendable, Equatable {
    public let openTag: String
    public let closeTag: String
    /// Whether, with thinking on, the generation prompt ends inside an opened block.
    public let opensInPrompt: Bool
    /// Whether the template reads `enable_thinking`. When it does not, switching thinking off still
    /// prefills an empty block — the convention every family here was trained on — but nothing in the
    /// template promises the model honours it.
    public let honoursDisabling: Bool
    /// What follows the assistant header with thinking on and with it off.
    public let enabledPrompt: String
    public let disabledPrompt: String

    public init(
        openTag: String = "<think>", closeTag: String = "</think>", opensInPrompt: Bool,
        honoursDisabling: Bool
    ) {
        self.openTag = openTag
        self.closeTag = closeTag
        self.opensInPrompt = opensInPrompt
        self.honoursDisabling = honoursDisabling
        enabledPrompt = opensInPrompt ? openTag + "\n" : ""
        disabledPrompt = openTag + "\n\n" + closeTag + "\n\n"
    }

    /// The format a rendered template showed: `enabledPrompt` and `disabledPrompt` are what it appended
    /// after the assistant header. Whether the prompt opens the block is read off `enabledPrompt`.
    public init(
        openTag: String = "<think>", closeTag: String = "</think>", enabledPrompt: String,
        disabledPrompt: String, honoursDisabling: Bool
    ) {
        self.openTag = openTag
        self.closeTag = closeTag
        self.enabledPrompt = enabledPrompt
        self.disabledPrompt = disabledPrompt
        self.honoursDisabling = honoursDisabling
        if let open = enabledPrompt.range(of: openTag, options: .backwards) {
            opensInPrompt = !enabledPrompt[open.upperBound...].contains(closeTag)
        } else {
            opensInPrompt = false
        }
    }

    /// The tags, for encoders that must map each to its single vocabulary id.
    public var tags: [String] { [openTag, closeTag] }

    /// The format `chatTemplate` describes, or `nil` for a model that does not reason.
    ///
    /// With no template at all, a vocabulary carrying both tags is taken to write them itself.
    public static func detect(
        chatTemplate: String?, hasToken: (String) -> Bool
    ) -> ReasoningFormat? {
        let open = "<think>"
        let close = "</think>"
        guard let template = chatTemplate else {
            guard hasToken(open), hasToken(close) else { return nil }
            return ReasoningFormat(opensInPrompt: false, honoursDisabling: false)
        }
        let honours = template.contains("enable_thinking")
        guard template.contains(open) || honours else { return nil }
        let opens = generationPromptLiterals(of: template)
            .contains { literal in
                !literal.contains(close) && (literal.hasSuffix(open + "\n") || literal.hasSuffix(open))
            }
        return ReasoningFormat(opensInPrompt: opens, honoursDisabling: honours)
    }

    /// What follows the assistant header: the opened block, the empty block that switches thinking off,
    /// or nothing for a model that opens the block itself.
    public func generationPrompt(thinking: Bool) -> String {
        thinking ? enabledPrompt : disabledPrompt
    }

    /// A past assistant turn as the template renders it.
    ///
    /// A family whose prompt opens the block shows every past turn with one, holding whatever reasoning
    /// `content` carried (usually none: a client sends back the answer it was given). Others keep only the
    /// answer — the earlier reasoning is not context the model was trained to read.
    public func historyContent(_ content: String) -> String {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        var reasoning = ""
        var answer = trimmed
        if let close = trimmed.range(of: closeTag) {
            var head = trimmed[..<close.lowerBound]
            if let open = head.range(of: openTag, options: .backwards) {
                head = head[open.upperBound...]
            }
            reasoning = head.trimmingCharacters(in: .whitespacesAndNewlines)
            let segments = trimmed.components(separatedBy: closeTag)
            answer = String((segments.last ?? "").drop { $0 == "\n" })
        }
        guard opensInPrompt else { return answer }
        return openTag + "\n" + reasoning + "\n" + closeTag + "\n\n" + answer
    }

    /// The string literals after the template's last `add_generation_prompt`, with `\n`-style escapes
    /// resolved: the text a generation prompt can append.
    static func generationPromptLiterals(of template: String) -> [String] {
        guard let marker = template.range(of: "add_generation_prompt", options: .backwards) else {
            return []
        }
        var literals: [String] = []
        var current = ""
        var quote: Character?
        var escaped = false
        for character in template[marker.upperBound...] {
            guard let open = quote else {
                if character == "'" || character == "\"" { quote = character }
                continue
            }
            if escaped {
                current.append(Self.unescape(character))
                escaped = false
            } else if character == "\\" {
                escaped = true
            } else if character == open {
                literals.append(current)
                current = ""
                quote = nil
            } else {
                current.append(character)
            }
        }
        return literals
    }

    private static func unescape(_ character: Character) -> Character {
        switch character {
            case "n": "\n"
            case "t": "\t"
            case "r": "\r"
            default: character
        }
    }
}
