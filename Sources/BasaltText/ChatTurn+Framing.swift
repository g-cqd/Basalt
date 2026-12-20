public import BasaltCore
import Foundation

extension ChatTurn {
    /// The turn for `GGUFTokenizer.formatChat`'s hand-written framing, for a checkpoint whose template does not
    /// render: tool calls as the JSON tags Basalt's own tool prompts ask for, a tool response as a tagged user turn,
    /// past reasoning in the model's tags (which the framing keeps or drops as its template would).
    public func framed(reasoning format: ReasoningFormat?) -> (role: String, content: String) {
        if role == "tool" {
            let name = name ?? toolCallID ?? "tool"
            return ("user", "<tool_response name=\"\(name)\">\(content)</tool_response>")
        }
        guard role == "assistant" else { return (role, content) }
        let calls = toolCalls.map { call in
            "<tool_call>{\"name\":\(TemplateValue.string(call.name).jsonText),"
                + "\"arguments\":\(call.arguments.jsonText)}</tool_call>"
        }
        var answer = ([content] + calls).filter { !$0.isEmpty }.joined(separator: "\n")
        if let reasoning, !reasoning.isEmpty, let format {
            answer = format.openTag + "\n" + reasoning + "\n" + format.closeTag + "\n\n" + answer
        }
        return ("assistant", answer)
    }
}

extension TemplateValue {
    /// A JSON document as a template value, object keys sorted so a prompt built from it is stable; `nil` when
    /// `text` is not JSON.
    public init?(json text: String) {
        guard let parsed = try? JSONSerialization.jsonObject(with: Data(text.utf8), options: .fragmentsAllowed)
        else { return nil }
        self.init(foundation: parsed)
    }

    init(foundation value: Any) {
        #if os(macOS) || os(iOS) || os(tvOS) || os(watchOS) || os(visionOS)
            if let number = value as? NSNumber, CFGetTypeID(number as CFTypeRef) == CFBooleanGetTypeID() {
                self = .boolean(number.boolValue)
                return
            }
        #else
            if let bool = value as? Bool {
                self = .boolean(bool)
                return
            }
        #endif
        switch value {
            case let number as NSNumber:
                let double = number.doubleValue
                self = double.rounded() == double && abs(double) < 1e15 ? .integer(number.intValue) : .number(double)
            case let string as String: self = .string(string)
            case let array as [Any]: self = .array(array.map(TemplateValue.init(foundation:)))
            case let object as [String: Any]:
                self = .object(object.keys.sorted().map { ($0, TemplateValue(foundation: object[$0] as Any)) })
            default: self = .null
        }
    }

    /// The value as compact JSON.
    public var jsonText: String {
        switch self {
            case .null: "null"
            case .boolean(let value): value ? "true" : "false"
            case .integer(let value): String(value)
            case .number(let value): value.isFinite ? String(value) : "null"
            case .string(let value): ToolCallSyntax.jsonString(value)
            case .array(let values): "[" + values.map(\.jsonText).joined(separator: ",") + "]"
            case .object(let entries):
                "{" + entries.map { ToolCallSyntax.jsonString($0.key) + ":" + $0.value.jsonText }.joined(separator: ",")
                    + "}"
        }
    }
}
