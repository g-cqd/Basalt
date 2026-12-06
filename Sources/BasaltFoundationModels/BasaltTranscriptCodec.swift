import BasaltCore
import Foundation
import FoundationModels

/// Translates `FoundationModels.Transcript` entries, `GenerationSchema`, and `ToolDefinition`s into
/// chat turns suitable for local GGUF models, and parses streamed `<think>...</think>` reasoning spans
/// and `<tool_call>{...}</tool_call>` invocations back into `LanguageModelExecutorGenerationChannel` events.
enum BasaltTranscriptCodec {
    static func renderMessages(
        transcript: Transcript,
        tools: [Transcript.ToolDefinition],
        schema: GenerationSchema?
    ) -> [(role: String, content: String)] {
        var messages: [(role: String, content: String)] = []
        var systemParts: [String] = []

        for entry in transcript {
            // `if case` instead of exhaustive `switch`: avoids both missing-case warnings under
            // `-warnings-as-errors` on SDKs that still declare `.data` and compile errors on Xcode 27.1+
            // SDKs where `Transcript.Entry.data` was removed.
            if case .instructions(let instructions) = entry {
                let text = renderSegments(instructions.segments)
                if !text.isEmpty { systemParts.append(text) }
            } else if case .prompt(let prompt) = entry {
                let text = renderSegments(prompt.segments)
                messages.append(("user", text))
            } else if case .response(let response) = entry {
                let text = renderSegments(response.segments)
                messages.append(("assistant", text))
            } else if case .reasoning(let reasoning) = entry {
                let text = renderSegments(reasoning.segments)
                if !text.isEmpty { messages.append(("assistant", "<think>\(text)</think>")) }
            } else if case .toolCalls(let calls) = entry {
                let formatted =
                    calls.map { call in
                        "<tool_call>{\"name\":\"\(call.toolName)\",\"arguments\":\(call.arguments.jsonString)}</tool_call>"
                    }
                    .joined(separator: "\n")
                messages.append(("assistant", formatted))
            } else if case .toolOutput(let output) = entry {
                let text = renderSegments(output.segments)
                messages.append(("user", "<tool_response name=\"\(output.toolName)\">\(text)</tool_response>"))
            }
        }

        if !tools.isEmpty {
            systemParts.append(renderToolSystemPrompt(tools))
        }
        if let schema, let json = encodeSchemaJSON(schema) {
            systemParts.append(
                "Respond ONLY with a single valid JSON document matching this JSON Schema:\n\(json)")
        }

        if !systemParts.isEmpty {
            messages.insert(("system", systemParts.joined(separator: "\n\n")), at: 0)
        }
        return messages
    }

    static func encodeSchemaJSON(_ schema: GenerationSchema) -> String? {
        guard let data = try? JSONEncoder().encode(schema) else { return nil }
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

    /// Parses optional `<think>...</think>` and `<tool_call>{...}</tool_call>` blocks out of a completed
    /// model response for non-schema calls.
    struct ParsedOutput: Sendable {
        struct ToolInvocation: Sendable {
            let name: String
            let argumentsJSON: String
        }

        let reasoning: String?
        let toolCalls: [ToolInvocation]
        let visibleText: String
    }

    static func parseOutput(_ raw: String) -> ParsedOutput {
        var remaining = raw
        var reasoningText: String?

        if let open = remaining.range(of: "<think>"),
            let close = remaining.range(of: "</think>", range: open.upperBound ..< remaining.endIndex)
        {
            reasoningText = String(remaining[open.upperBound ..< close.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            remaining.removeSubrange(open.lowerBound ..< close.upperBound)
        }

        var calls: [ParsedOutput.ToolInvocation] = []
        while let open = remaining.range(of: "<tool_call>"),
            let close = remaining.range(of: "</tool_call>", range: open.upperBound ..< remaining.endIndex)
        {
            let body = String(remaining[open.upperBound ..< close.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = body.data(using: .utf8),
                let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let name = obj["name"] as? String
            {
                let argsObj = obj["arguments"] ?? [:]
                let argsJSON: String
                if let str = argsObj as? String {
                    argsJSON = str
                } else if let argsData = try? JSONSerialization.data(withJSONObject: argsObj),
                    let str = String(data: argsData, encoding: .utf8)
                {
                    argsJSON = str
                } else {
                    argsJSON = "{}"
                }
                calls.append(.init(name: name, argumentsJSON: argsJSON))
            }
            remaining.removeSubrange(open.lowerBound ..< close.upperBound)
        }

        return ParsedOutput(
            reasoning: reasoningText,
            toolCalls: calls,
            visibleText: remaining.trimmingCharacters(in: .whitespacesAndNewlines))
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
