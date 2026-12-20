import Foundation

/// The tool calls in a completion's answer, in either syntax the models here write.
///
/// - **JSON**, `<tool_call>{"name": …, "arguments": {…}}</tool_call>`: what Basalt's own tool prompts ask for,
///   and what Hermes-style templates teach.
/// - **Qwen3-Coder**, `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>…</function></tool_call>`: what
///   Qwen3.5, Qwen3-Coder and Ornith are trained on. It looks like XML and is not: `<function=NAME>` is no
///   element, and values are raw text — the code a coding agent writes, `<` and `&&` included — so a conforming
///   XML reader refuses real calls (`AemiXML` rejects one at byte 21, and one whose value holds code even after
///   rewriting the tags to attributes). Read the way vLLM's `qwen3_coder` parser reads it: a value runs to its
///   closing tag, one newline either side is the template's, and each is typed by the tool's JSON Schema —
///   `integer`, `number`, `boolean`, `object` and `array` become JSON values when the text parses as one,
///   everything else a string.
///
/// A final block the model left unclosed (generation stopped at the end-of-turn token) is read to the end.
public enum ToolCallSyntax {
    public struct Call: Sendable, Equatable {
        public let name: String
        /// A JSON object, keys in the order the model wrote them (sorted, for the JSON syntax).
        public let arguments: String
    }

    static let openTag = "<tool_call>"
    static let closeTag = "</tool_call>"

    /// The calls in `text`. `parameterType(tool, parameter)` is the parameter's JSON Schema type, or `nil`.
    public static func calls(
        in text: String, parameterType: (_ tool: String, _ parameter: String) -> String? = { _, _ in nil }
    ) -> [Call] {
        blocks(in: text)
            .compactMap { body in
                let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
                return jsonCall(trimmed) ?? functionCall(trimmed, parameterType: parameterType)
            }
    }

    /// `text` without its tool-call blocks.
    public static func strip(_ text: String) -> String {
        var result = text
        while let open = result.range(of: openTag) {
            let end =
                result.range(of: closeTag, range: open.upperBound ..< result.endIndex)?.upperBound ?? result.endIndex
            result.removeSubrange(open.lowerBound ..< end)
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The type of `parameter` in a JSON Schema object (`properties.<parameter>.type`), the first non-`null` one
    /// where several are allowed.
    public static func parameterType(of parameter: String, inSchema schema: [String: Any]) -> String? {
        guard let properties = schema["properties"] as? [String: Any],
            let property = properties[parameter] as? [String: Any]
        else { return nil }
        if let type = property["type"] as? String { return type }
        return (property["type"] as? [Any])?.lazy.compactMap { $0 as? String }.first { $0 != "null" }
    }

    /// The bodies between the tags; the last may run to the end of `text`.
    static func blocks(in text: String) -> [Substring] {
        var bodies: [Substring] = []
        var cursor = text.startIndex
        while let open = text.range(of: openTag, range: cursor ..< text.endIndex) {
            let close = text.range(of: closeTag, range: open.upperBound ..< text.endIndex)
            bodies.append(text[open.upperBound ..< (close?.lowerBound ?? text.endIndex)])
            cursor = close?.upperBound ?? text.endIndex
        }
        return bodies
    }

    static func jsonCall(_ body: String) -> Call? {
        guard body.hasPrefix("{"),
            let object = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any],
            let name = object["name"] as? String
        else { return nil }
        let arguments = object["arguments"] ?? [String: Any]()
        if let string = arguments as? String { return Call(name: name, arguments: string) }
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: arguments, options: [.sortedKeys, .withoutEscapingSlashes])
        else { return Call(name: name, arguments: "{}") }
        return Call(name: name, arguments: String(decoding: data, as: UTF8.self))
    }

    static func functionCall(_ body: String, parameterType: (String, String) -> String?) -> Call? {
        guard let start = body.range(of: "<function="),
            let nameEnd = body.range(of: ">", range: start.upperBound ..< body.endIndex)
        else { return nil }
        let name = body[start.upperBound ..< nameEnd.lowerBound].trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return nil }
        let end =
            body.range(of: "</function>", range: nameEnd.upperBound ..< body.endIndex)?.lowerBound ?? body.endIndex
        let entries = parameters(in: body[nameEnd.upperBound ..< end])
            .map { key, value in jsonString(key) + ":" + typed(value, as: parameterType(name, key)) }
        return Call(name: name, arguments: "{" + entries.joined(separator: ",") + "}")
    }

    /// `<parameter=KEY>VALUE</parameter>` pairs in order; a value missing its closing tag runs to the next
    /// parameter or the end.
    static func parameters(in body: Substring) -> [(key: String, value: String)] {
        var pairs: [(key: String, value: String)] = []
        var cursor = body.startIndex
        while let open = body.range(of: "<parameter=", range: cursor ..< body.endIndex),
            let keyEnd = body.range(of: ">", range: open.upperBound ..< body.endIndex)
        {
            let key = body[open.upperBound ..< keyEnd.lowerBound].trimmingCharacters(in: .whitespaces)
            let close = body.range(of: "</parameter>", range: keyEnd.upperBound ..< body.endIndex)
            let next = body.range(of: "<parameter=", range: keyEnd.upperBound ..< body.endIndex)
            let valueEnd = [close?.lowerBound, next?.lowerBound].compactMap(\.self).min() ?? body.endIndex
            var value = body[keyEnd.upperBound ..< valueEnd]
            if value.hasPrefix("\n") { value = value.dropFirst() }
            if value.hasSuffix("\n") { value = value.dropLast() }
            pairs.append((key, String(value)))
            cursor = close.map(\.upperBound) ?? valueEnd
        }
        return pairs
    }

    /// `raw` as a JSON value of `type`: its own text when it parses as one, else a string.
    static func typed(_ raw: String, as type: String?) -> String {
        let string = jsonString(raw)
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let type, type != "string" else { return string }
        if type == "boolean" {
            let lowered = trimmed.lowercased()
            return lowered == "true" || lowered == "false" ? lowered : string
        }
        guard let parsed = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8), options: .fragmentsAllowed)
        else { return string }
        #if os(macOS) || os(iOS) || os(tvOS) || os(watchOS) || os(visionOS)
            let isNumber = parsed is NSNumber && CFGetTypeID(parsed as CFTypeRef) != CFBooleanGetTypeID()
        #else
            let isNumber = parsed is NSNumber && !(parsed is Bool)
        #endif
        let matches =
            switch type {
                case "integer": isNumber && !trimmed.contains(where: { ".eE".contains($0) })
                case "number": isNumber
                case "object": parsed is [String: Any]
                case "array": parsed is [Any]
                default: false
            }
        return matches || parsed is NSNull ? trimmed : string
    }

    /// `text` as a JSON string literal.
    static func jsonString(_ text: String) -> String {
        let data = try? JSONSerialization.data(
            withJSONObject: text, options: [.fragmentsAllowed, .withoutEscapingSlashes])
        return data.map { String(decoding: $0, as: UTF8.self) } ?? "\"\""
    }
}
