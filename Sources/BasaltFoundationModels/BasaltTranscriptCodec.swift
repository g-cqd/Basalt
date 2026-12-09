import BasaltCore
import BasaltText
import Foundation
import FoundationModels

/// Translates `FoundationModels.Transcript` entries, `GenerationSchema`, and `ToolDefinition`s into the turns
/// and tools a model's chat template reads, and parses tool calls — JSON or Qwen3-Coder syntax — back out of a
/// completed answer. Reasoning is separated as it streams, by `ReasoningSplitter`, not here.
enum BasaltTranscriptCodec {
    /// A transcript as the model's template reads it: turns, and the tools when the template renders them.
    struct Conversation {
        var turns: [ChatTurn]
        var tools: [TemplateValue]
    }

    /// The transcript's turns. An assistant turn is the reasoning, tool calls and response entries that follow
    /// one another; tools go to the template when it reads them and into the system turn as Basalt's JSON tool
    /// instructions when it does not; a schema always adds its instruction to the system turn.
    static func conversation(
        transcript: Transcript, tools: [Transcript.ToolDefinition], schema: GenerationSchema?,
        templateReadsTools: Bool
    ) -> Conversation {
        var turns: [ChatTurn] = []
        var systemParts: [String] = []
        var pending: ChatTurn?
        func flush() {
            if let turn = pending { turns.append(turn) }
            pending = nil
        }
        for entry in transcript {
            // `if case` instead of exhaustive `switch`: avoids both missing-case warnings under
            // `-warnings-as-errors` on SDKs that still declare `.data` and compile errors on Xcode 27.1+
            // SDKs where `Transcript.Entry.data` was removed.
            if case .instructions(let instructions) = entry {
                let text = renderSegments(instructions.segments)
                if !text.isEmpty { systemParts.append(text) }
            } else if case .prompt(let prompt) = entry {
                flush()
                turns.append(ChatTurn(role: "user", content: renderSegments(prompt.segments)))
            } else if case .reasoning(let reasoning) = entry {
                var turn = pending ?? ChatTurn(role: "assistant", content: "")
                turn.reasoning = (turn.reasoning ?? "") + renderSegments(reasoning.segments)
                pending = turn
            } else if case .toolCalls(let calls) = entry {
                var turn = pending ?? ChatTurn(role: "assistant", content: "")
                turn.toolCalls += calls.map { call in
                    ChatToolCall(
                        id: call.id, name: call.toolName,
                        arguments: TemplateValue(json: call.arguments.jsonString) ?? .object([]))
                }
                pending = turn
            } else if case .response(let response) = entry {
                var turn = pending ?? ChatTurn(role: "assistant", content: "")
                turn.content += renderSegments(response.segments)
                pending = turn
                flush()
            } else if case .toolOutput(let output) = entry {
                flush()
                turns.append(
                    ChatTurn(
                        role: "tool", content: renderSegments(output.segments), toolCallID: output.id,
                        name: output.toolName))
            }
        }
        flush()
        var templateTools: [TemplateValue] = []
        if templateReadsTools {
            templateTools = tools.map(templateValue)
        } else if !tools.isEmpty {
            systemParts.append(renderToolSystemPrompt(tools))
        }
        if let schema, let json = encodeSchemaJSON(schema) {
            systemParts.append("Respond ONLY with a single valid JSON document matching this JSON Schema:\n\(json)")
        }
        if !systemParts.isEmpty {
            turns.insert(ChatTurn(role: "system", content: systemParts.joined(separator: "\n\n")), at: 0)
        }
        return Conversation(turns: turns, tools: templateTools)
    }

    /// A tool as `tools[i]` in the OpenAI shape.
    static func templateValue(_ tool: Transcript.ToolDefinition) -> TemplateValue {
        let parameters = encodeSchemaJSON(tool.parameters).flatMap { TemplateValue(json: $0) } ?? .object([])
        return .object([
            ("type", .string("function")),
            (
                "function",
                .object([
                    ("name", .string(tool.name)), ("description", .string(tool.description)),
                    ("parameters", parameters)
                ])
            )
        ])
    }

    /// The JSON Schema type of each tool's parameters, for typing Qwen3-Coder call arguments.
    static func parameterTypes(_ tools: [Transcript.ToolDefinition]) -> [String: [String: Any]] {
        var schemas: [String: [String: Any]] = [:]
        for tool in tools {
            guard let json = encodeSchemaJSON(tool.parameters),
                let schema = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
            else { continue }
            schemas[tool.name] = schema
        }
        return schemas
    }

    static func encodeSchemaJSON(_ schema: GenerationSchema) -> String? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let data = try? encoder.encode(schema) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func renderSegments(_ segments: [Transcript.Segment]) -> String {
        var parts: [String] = []
        for segment in segments {
            if case .text(let text) = segment {
                parts.append(text.content)
            } else if case .structure(let structured) = segment {
                parts.append(structured.content.jsonString)
            }
        }
        return parts.joined(separator: "\n")
    }

    private static func renderToolSystemPrompt(_ tools: [Transcript.ToolDefinition]) -> String {
        var lines: [String] = [
            "You have access to the following tools. To call a tool, output ONLY:",
            "<tool_call>{\"name\":\"<tool_name>\",\"arguments\":{...}}</tool_call>",
            "Available tools:"
        ]
        for tool in tools {
            let params = encodeSchemaJSON(tool.parameters) ?? "{}"
            lines.append("- \(tool.name): \(tool.description) | parameters: \(params)")
        }
        return lines.joined(separator: "\n")
    }

    /// The tool calls and visible text of a completed answer (reasoning already streamed apart), in either tool
    /// syntax, arguments typed by `tools`' schemas.
    static func parseAnswer(
        _ answer: String, tools: [Transcript.ToolDefinition]
    ) -> (toolCalls: [ToolCallSyntax.Call], visibleText: String) {
        let schemas = parameterTypes(tools)
        let calls = ToolCallSyntax.calls(in: answer) { tool, parameter in
            schemas[tool].flatMap { ToolCallSyntax.parameterType(of: parameter, inSchema: $0) }
        }
        return (calls, ToolCallSyntax.strip(answer))
    }

    /// Maps Apple `FoundationModels.GenerationOptions` into Basalt's `BasaltCore.GenerationOptions`.
    static func mapOptions(
        _ fm: FoundationModels.GenerationOptions,
        defaultMaxTokens: Int,
        stopTokens: Set<Int>
    ) -> BasaltCore.GenerationOptions {
        let maxTokens = Swift.max(1, fm.maximumResponseTokens ?? defaultMaxTokens)
        let policy: SamplingPolicy
        var seed: UInt64 = 0
        if let mode = fm.samplingMode {
            switch mode.kind {
                case .greedy:
                    policy = .greedy
                case .randomTopK(let k, let s):
                    let cfg = SamplingConfiguration(
                        temperature: Float(fm.temperature ?? 0.7),
                        topK: k)
                    policy = .configured(cfg)
                    seed = s ?? 0
                case .randomProbabilityThreshold(let p, let s):
                    let cfg = SamplingConfiguration(
                        temperature: Float(fm.temperature ?? 0.7),
                        topP: Float(p))
                    policy = .configured(cfg)
                    seed = s ?? 0
                @unknown default:
                    policy = .greedy
            }
        } else if let temp = fm.temperature, temp > 0 {
            policy = .temperature(Float(temp))
        } else {
            policy = .greedy
        }
        return BasaltCore.GenerationOptions(
            maximumTokens: maxTokens,
            policy: policy,
            seed: seed,
            stopTokens: stopTokens)
    }
}
