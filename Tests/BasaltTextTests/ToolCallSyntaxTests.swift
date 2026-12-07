import Foundation
import Testing

@testable import BasaltText

@Suite("Tool-call syntax: JSON and Qwen3-Coder")
struct ToolCallSyntaxTests {
    private static var schemas: [String: [String: Any]] {
        [
            "write_file": [
                "type": "object",
                "properties": [
                    "path": ["type": "string"], "content": ["type": "string"], "mode": ["type": ["integer", "null"]],
                    "append": ["type": "boolean"], "options": ["type": "object"], "lines": ["type": "array"],
                    "ratio": ["type": "number"]
                ]
            ]
        ]
    }

    private static func calls(_ text: String) -> [ToolCallSyntax.Call] {
        ToolCallSyntax.calls(in: text) { tool, parameter in
            schemas[tool].flatMap { ToolCallSyntax.parameterType(of: parameter, inSchema: $0) }
        }
    }

    private static func arguments(_ call: ToolCallSyntax.Call) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(call.arguments.utf8)) as? [String: Any])
    }

    /// What a coding agent's call looks like: a value full of `<` and `&&`, which no XML reader accepts.
    @Test func `a value holding code is read verbatim, one template newline either side dropped`() throws {
        let code = "if a < b && c > 0 {\n    print(\"<ok>\")\n}\n"
        let text =
            "Writing it.\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nmain.swift\n</parameter>\n"
            + "<parameter=content>\n\(code)\n</parameter>\n</function>\n</tool_call>"
        let calls = Self.calls(text)
        #expect(calls.count == 1)
        #expect(calls.first?.name == "write_file")
        let arguments = try Self.arguments(try #require(calls.first))
        #expect(arguments["path"] as? String == "main.swift")
        #expect(arguments["content"] as? String == code)
        #expect(ToolCallSyntax.strip(text) == "Writing it.")
    }

    @Test func `values are typed by the schema, and stay strings where they do not parse`() throws {
        let text = """
            <tool_call>
            <function=write_file>
            <parameter=mode>
            420
            </parameter>
            <parameter=append>
            True
            </parameter>
            <parameter=options>
            {"atomic": true}
            </parameter>
            <parameter=lines>
            [1, 2]
            </parameter>
            <parameter=ratio>
            0.5
            </parameter>
            <parameter=path>
            42
            </parameter>
            </function>
            </tool_call>
            """
        let call = try #require(Self.calls(text).first)
        #expect(
            call.arguments
                == #"{"mode":420,"append":true,"options":{"atomic": true},"lines":[1, 2],"ratio":0.5,"path":"42"}"#)
        let untyped = try #require(
            ToolCallSyntax.calls(in: "<tool_call><function=f><parameter=x>\n7\n</parameter></function></tool_call>")
                .first)
        #expect(untyped.arguments == #"{"x":"7"}"#)
        let notAnInteger = try #require(
            Self.calls("<tool_call><function=write_file><parameter=mode>\n4.5\n</parameter></function></tool_call>")
                .first)
        #expect(notAnInteger.arguments == #"{"mode":"4.5"}"#)
    }

    @Test func `several calls, a missing closing tag, and the JSON syntax`() throws {
        let text = """
            <tool_call>
            <function=a>
            <parameter=x>
            1
            </parameter>
            </function>
            </tool_call>
            <tool_call>
            {"name": "b", "arguments": {"y": "two", "z": 3}}
            </tool_call>
            <tool_call>
            <function=c>
            <parameter=p>
            unclosed value
            """
        let calls = ToolCallSyntax.calls(in: text)
        #expect(calls.map(\.name) == ["a", "b", "c"])
        #expect(calls[1].arguments == #"{"y":"two","z":3}"#)
        #expect(calls[2].arguments == #"{"p":"unclosed value"}"#)
        #expect(ToolCallSyntax.strip(text).isEmpty)
        #expect(ToolCallSyntax.calls(in: "<tool_call>\nnot a call\n</tool_call>").isEmpty)
        #expect(ToolCallSyntax.calls(in: "No tools here.").isEmpty)
    }

    @Test func `template values round-trip through JSON with sorted keys`() throws {
        let value = try #require(TemplateValue(json: #"{"b": [1, 2.5, true, null], "a": {"c": "d/e"}}"#))
        #expect(value.jsonText == #"{"a":{"c":"d/e"},"b":[1,2.5,true,null]}"#)
    }
}
