#if canImport(FoundationModels, _version: 2)
    import BasaltEngine
    import Foundation
    import FoundationModels

    /// Translates `FoundationModels.Transcript`, `GenerationSchema`, `ToolDefinition`, and
    /// `FoundationModels.GenerationOptions` into `BasaltEngineSession` request inputs so Apple `FoundationModels`
    /// executes the exact same prompt, grammar, reasoning, tool-call and prefix-reuse paths as the engine and server.
    @available(macOS 27.0, *)
    enum BasaltTranscriptCodec {
        /// Sampling fields decoded from `FoundationModels.GenerationOptions`.
        struct Sampling {
            var maxTokens: Int?
            var temperature: Float?
            var topK: Int?
            var topP: Float?
            var seed: UInt64 = 0
        }

        /// Translates `transcript` into `BasaltEngineSession.Turn`s. Adjacent assistant reasoning, tool-call and
        /// response entries coalesce into one assistant turn; system instructions stay at the front.
        static func turns(from transcript: Transcript) -> [BasaltEngineSession.Turn] {
            var result: [BasaltEngineSession.Turn] = []
            var systemParts: [String] = []
            var pending: BasaltEngineSession.Turn?
            func flush() {
                if let turn = pending { result.append(turn) }
                pending = nil
            }
            for entry in transcript {
                // `if case` avoids both missing-case warnings under `-warnings-as-errors` on SDKs that still declare
                // `.data` and compile errors on Xcode 27.1+ SDKs where `Transcript.Entry.data` was removed.
                if case .instructions(let instructions) = entry {
                    let text = renderSegments(instructions.segments)
                    if !text.isEmpty { systemParts.append(text) }
                } else if case .prompt(let prompt) = entry {
                    flush()
                    result.append(.init(role: "user", content: renderSegments(prompt.segments)))
                } else if case .reasoning(let reasoning) = entry {
                    var turn = pending ?? .init(role: "assistant", content: "")
                    turn.reasoning = (turn.reasoning ?? "") + renderSegments(reasoning.segments)
                    pending = turn
                } else if case .toolCalls(let calls) = entry {
                    var turn = pending ?? .init(role: "assistant", content: "")
                    turn.toolCalls += calls.map { call in
                        ToolCallWire(
                            id: call.id,
                            function: ToolFunctionWire(name: call.toolName, arguments: call.arguments.jsonString))
                    }
                    pending = turn
                } else if case .response(let response) = entry {
                    var turn = pending ?? .init(role: "assistant", content: "")
                    turn.content += renderSegments(response.segments)
                    pending = turn
                    flush()
                } else if case .toolOutput(let output) = entry {
                    flush()
                    result.append(
                        .init(
                            role: "tool", content: renderSegments(output.segments),
                            toolCallID: output.id, name: output.toolName))
                }
            }
            flush()
            if !systemParts.isEmpty {
                result.insert(.init(role: "system", content: systemParts.joined(separator: "\n\n")), at: 0)
            }
            return result
        }

        /// Converts FoundationModels tool definitions into `ToolDefinitionWire`.
        static func tools(from definitions: [Transcript.ToolDefinition]) -> [ToolDefinitionWire] {
            let decoder = JSONDecoder()
            return definitions.map { tool in
                let parameters: RawJSONValue? =
                    encodeSchemaJSON(tool.parameters)
                    .flatMap { try? decoder.decode(RawJSONValue.self, from: Data($0.utf8)) }
                return ToolDefinitionWire(
                    function: .init(name: tool.name, description: tool.description, parameters: parameters))
            }
        }

        /// Deterministic JSON Schema string (`sortedKeys` prevents per-process `Dictionary` hash-seed drift).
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

        /// Maps Apple `FoundationModels.GenerationOptions` into `BasaltEngineSession` sampling parameters.
        static func sampling(from fm: FoundationModels.GenerationOptions) -> Sampling {
            var out = Sampling(maxTokens: fm.maximumResponseTokens.map { Swift.max(1, $0) })
            if let mode = fm.samplingMode {
                switch mode.kind {
                    case .greedy:
                        out.temperature = 0
                    case .randomTopK(let k, let s):
                        out.temperature = Float(fm.temperature ?? 0.7)
                        out.topK = k
                        out.seed = s ?? 0
                    case .randomProbabilityThreshold(let p, let s):
                        out.temperature = Float(fm.temperature ?? 0.7)
                        out.topP = Float(p)
                        out.seed = s ?? 0
                    @unknown default:
                        out.temperature = 0
                }
            } else if let temp = fm.temperature, temp > 0 {
                out.temperature = Float(temp)
            } else {
                out.temperature = 0
            }
            return out
        }
    }
#endif
