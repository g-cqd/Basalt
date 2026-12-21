import Foundation
import Jinja

/// A checkpoint's chat template is a Jinja program; both formats ship the same thing under different names — GGUF's `tokenizer.chat_template`, Hugging Face's `chat_template` in `tokenizer_config.json`.
public struct ChatTemplate: Sendable {
    /// Upper bound on chat template source length (256 KiB) to bound parser/lexer work on hostile checkpoints (CWE-400).
    public static let maxSourceBytes = 256 * 1_024
    /// Upper bound on macro definitions / nesting depth permitted in untrusted chat templates (CWE-674).
    public static let maxBlockNestingDepth = 32
    /// Upper bound on a single `range(...)` span permitted inside a chat template (CWE-770).
    public static let maxRangeLength = 10_000
    /// Upper bound on rendered prompt length (16 MiB) before rejecting runaway template expansion (CWE-400).
    public static let maxRenderedBytes = 16 * 1_024 * 1_024

    private let template: Template
    /// Whether the template reads the `tools` variable. One that does not would drop the tools without a word, so a
    /// caller that has tools describes them some other way.
    public let readsTools: Bool
    /// The Jinja source, as the checkpoint ships it.
    public let source: String

    /// Templates reference these by name (Llama 3: `{{ bos_token }}`, TinyLlama: `{{ eos_token }}` every turn); Jinja renders an unset name as nothing, silently dropping it if not supplied here.
    private let tokenStrings: [String: String]

    public init(source: String, tokenStrings: [String: String] = [:]) throws(TokenizerError) {
        try Self.validateTemplateSource(source)
        do {
            // Both flags match what `transformers` renders with — without them, the template's own indentation and block delimiters land in the prompt.
            template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
        self.tokenStrings = tokenStrings
        readsTools = source.contains("tools")
        self.source = source
    }

    /// Renders `messages` with `tools` and template `variables` (`enable_thinking`, …), as `transformers`'
    /// `apply_chat_template` does with keyword arguments.
    public func render(
        messages: [ChatTurn], tools: [TemplateValue] = [], variables: [String: TemplateValue] = [:],
        addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> String {
        var context: [String: Value] = [
            "messages": .array(messages.map(\.templateValue.jinja)),
            "add_generation_prompt": .boolean(addingGenerationPrompt),
            "range": .function(Self.boundedRange)
        ]
        if !tools.isEmpty { context["tools"] = .array(tools.map(\.jinja)) }
        for (name, value) in variables where name != "range" { context[name] = value.jinja }
        for (name, text) in tokenStrings where name != "range" { context[name] = .string(text) }
        return try renderBounded(context)
    }

    /// Throws `chatTemplateFailed` for templates that deliberately raise — several refuse a system message, and several refuse two user turns in a row.
    public func render(
        _ messages: [ChatMessage], addingGenerationPrompt: Bool = true
    ) throws(TokenizerError) -> String {
        var context: [String: Value] = [
            "messages": .array(
                messages.map { message in
                    .object([
                        "role": .string(message.role.rawValue),
                        "content": .string(message.content)
                    ])
                }),
            "add_generation_prompt": .boolean(addingGenerationPrompt),
            "range": .function(Self.boundedRange)
        ]
        for (name, text) in tokenStrings where name != "range" { context[name] = .string(text) }
        return try renderBounded(context)
    }

    private func renderBounded(_ context: [String: Value]) throws(TokenizerError) -> String {
        let rendered: String
        do {
            // `swift-jinja` overwrites root-environment entries with `Globals.builtIn` inside
            // `Interpreter.interpret`, so wrap the built-ins in a child environment whose `"range"`
            // shadows `Globals.range` (which otherwise allocates unbounded `[Value]` arrays).
            let rootEnv = Environment()
            let childEnv = Environment(parent: rootEnv, initial: context)
            rendered = try template.render([:], environment: childEnv)
        } catch {
            throw TokenizerError.chatTemplateFailed(reason: String(describing: error))
        }
        guard rendered.utf8.count <= Self.maxRenderedBytes else {
            throw TokenizerError.chatTemplateFailed(
                reason: "rendered prompt exceeds \(Self.maxRenderedBytes) byte safety limit")
        }
        return rendered
    }

    /// Bounded replacement for `Jinja.Globals.range` so a hostile checkpoint template cannot OOM the host
    /// with `range(1000000000)` (CWE-770).
    @Sendable
    private static func boundedRange(
        _ args: [Value],
        _ kwargs: [String: Value],
        _ env: Environment
    ) throws -> Value {
        let start: Int
        let stop: Int
        let step: Int
        switch args.count {
            case 1:
                guard case .int(let stopValue) = args[0] else {
                    throw JinjaError.runtime("range() stop argument must be an integer")
                }
                start = 0
                stop = stopValue
                step = 1
            case 2:
                guard case .int(let startValue) = args[0], case .int(let stopValue) = args[1] else {
                    throw JinjaError.runtime("range() arguments must be integers")
                }
                start = startValue
                stop = stopValue
                step = 1
            case 3:
                guard case .int(let startValue) = args[0],
                    case .int(let stopValue) = args[1],
                    case .int(let stepValue) = args[2]
                else {
                    throw JinjaError.runtime("range() arguments must be integers")
                }
                start = startValue
                stop = stopValue
                step = stepValue
            default:
                throw JinjaError.runtime("range() takes 1 to 3 arguments")
        }
        guard step != 0 else {
            throw JinjaError.runtime("range() step argument must not be zero")
        }
        let span: Int
        if step > 0, start < stop {
            let (diff, overflow) = stop.subtractingReportingOverflow(start)
            span = overflow ? Int.max : (diff - 1) / step + 1
        } else if step < 0, start > stop {
            let (diff, overflow) = start.subtractingReportingOverflow(stop)
            let absStep = step == Int.min ? Int.max : -step
            span = overflow ? Int.max : (diff - 1) / absStep + 1
        } else {
            span = 0
        }
        guard span <= Self.maxRangeLength else {
            throw JinjaError.runtime("range() length \(span) exceeds chat template limit (\(Self.maxRangeLength))")
        }
        return try Globals.range(args, kwargs, env)
    }

    /// Statically rejects hostile chat templates before `swift-jinja` evaluates them:
    /// - oversized source (> 256 KiB)
    /// - excessive block nesting depth (> 32)
    /// - recursive macros (self- or mutually-recursive `{% macro ... %}` definitions, which overflow the
    ///   native stack in `swift-jinja` — CWE-674).
    private static func validateTemplateSource(_ source: String) throws(TokenizerError) {
        guard source.utf8.count <= maxSourceBytes else {
            throw TokenizerError.chatTemplateFailed(
                reason: "chat template exceeds \(maxSourceBytes) byte safety limit")
        }
        var nesting = 0
        var macroBodies: [String: String] = [:]
        var activeMacroName: String?
        var activeMacroStart: String.Index?

        var cursor = source.startIndex
        while let openRange = source[cursor...].range(of: "{%") {
            guard let closeRange = source[openRange.upperBound...].range(of: "%}") else { break }
            let rawTag = source[openRange.upperBound ..< closeRange.lowerBound]
            let tag = rawTag.trimmingCharacters(in: .whitespacesAndNewlines)
            let stripped = tag.hasPrefix("-") ? String(tag.dropFirst()).trimmingCharacters(in: .whitespaces) : tag
            let keyword = stripped.prefix { $0.isLetter || $0 == "_" }

            switch keyword {
                case "for", "if", "macro", "call", "filter", "block":
                    nesting += 1
                    guard nesting <= maxBlockNestingDepth else {
                        throw TokenizerError.chatTemplateFailed(
                            reason: "chat template nesting depth exceeds \(maxBlockNestingDepth)")
                    }
                    if keyword == "macro" {
                        let afterMacro = stripped.dropFirst("macro".count).drop { $0.isWhitespace }
                        let name = String(afterMacro.prefix { $0.isLetter || $0.isNumber || $0 == "_" })
                        if !name.isEmpty {
                            activeMacroName = name
                            activeMacroStart = closeRange.upperBound
                        }
                    }
                case "endfor", "endif", "endmacro", "endcall", "endfilter", "endblock":
                    nesting = max(0, nesting - 1)
                    if keyword == "endmacro", let name = activeMacroName, let start = activeMacroStart {
                        macroBodies[name] = String(source[start ..< openRange.lowerBound])
                        activeMacroName = nil
                        activeMacroStart = nil
                    }
                default:
                    break
            }
            cursor = closeRange.upperBound
        }

        // Guard `range(...)` calls in the source because `swift-jinja`'s `Interpreter.interpret`
        // copies `environment.variables` into a fresh root `Environment(initial:)` that overwrites
        // any `"range"` override with `Globals.builtIn["range"]` (which allocates unbounded arrays).
        try validateRangeCalls(in: source)

        // Detect self- or mutually-recursive macro call cycles (CWE-674).
        if !macroBodies.isEmpty {
            let names = Set(macroBodies.keys)
            var edges: [String: Set<String>] = [:]
            for (name, body) in macroBodies {
                var callees: Set<String> = []
                for candidate in names where containsCall(of: candidate, in: body) {
                    callees.insert(candidate)
                }
                edges[name] = callees
            }
            // Standard 3-color iterative DFS cycle check.
            var state: [String: UInt8] = [:]  // 1 = visiting, 2 = done
            for root in names where state[root] == nil {
                var stack: [(String, [String])] = [(root, Array(edges[root] ?? []))]
                state[root] = 1
                while !stack.isEmpty {
                    let topIdx = stack.count - 1
                    if let next = stack[topIdx].1.popLast() {
                        if state[next] == 1 {
                            throw TokenizerError.chatTemplateFailed(
                                reason: "recursive Jinja macro '\(next)' is not permitted in chat templates")
                        }
                        if state[next] == nil {
                            state[next] = 1
                            stack.append((next, Array(edges[next] ?? [])))
                        }
                    } else {
                        let finished = stack.removeLast().0
                        state[finished] = 2
                    }
                }
            }
        }
    }

    /// Scans `range(...)` calls in a Jinja template and rejects literal spans exceeding `maxRangeLength`
    /// (defending against `swift-jinja`'s unbounded `Globals.range` array allocation — CWE-770).
    private static func validateRangeCalls(in source: String) throws(TokenizerError) {
        var searchStart = source.startIndex
        while let range = source[searchStart...].range(of: "range") {
            let beforeOK =
                range.lowerBound == source.startIndex
                || !isIdentChar(source[source.index(before: range.lowerBound)])
            var idx = range.upperBound
            while idx < source.endIndex, source[idx].isWhitespace {
                idx = source.index(after: idx)
            }
            if beforeOK, idx < source.endIndex, source[idx] == "(" {
                let argsStart = source.index(after: idx)
                var depth = 1
                var scan = argsStart
                while scan < source.endIndex, depth > 0 {
                    let ch = source[scan]
                    if ch == "(" { depth += 1 } else if ch == ")" { depth -= 1 }
                    if depth > 0 { scan = source.index(after: scan) }
                }
                if depth == 0 {
                    let argsText = String(source[argsStart ..< scan])
                    let parts = argsText.split(separator: ",")
                        .map {
                            $0.trimmingCharacters(in: .whitespacesAndNewlines)
                        }
                    for part in parts {
                        if let n = Int(part), abs(n) > maxRangeLength {
                            throw TokenizerError.chatTemplateFailed(
                                reason: "range() bound \(n) exceeds chat template limit (\(maxRangeLength))")
                        }
                    }
                }
            }
            searchStart = range.upperBound
        }
    }

    private static func containsCall(of identifier: String, in text: String) -> Bool {
        var searchStart = text.startIndex
        while let range = text[searchStart...].range(of: identifier) {
            let beforeOK =
                range.lowerBound == text.startIndex
                || !isIdentChar(text[text.index(before: range.lowerBound)])
            var after = range.upperBound
            while after < text.endIndex, text[after].isWhitespace {
                after = text.index(after: after)
            }
            if beforeOK, after < text.endIndex, text[after] == "(" {
                return true
            }
            searchStart = range.upperBound
        }
        return false
    }

    private static func isIdentChar(_ ch: Character) -> Bool {
        ch.isLetter || ch.isNumber || ch == "_"
    }
}
