import AemiJSON
public import AemiMCP
import BasaltCore
import BasaltEngine
import Foundation

/// Model Context Protocol (`AemiMCP`) server exposing Basalt inference as native MCP tools:
/// - `basalt_model_info`: architecture, layers, heads, vocabulary size, active compute backends
/// - `basalt_generate`: local LLM text generation with an optional system prompt and the generation controls the HTTP
///   endpoints take, under the OpenAI chat names (sampling, penalties, seed, stops, a JSON Schema, thinking)
/// - `basalt_embed`: local L2-normalised dense embedding vector
public enum BasaltMCPServerFactory {
    private struct ModelInfoPayload: Encodable, Sendable {
        let model: String
        let architecture: String
        let layers: Int
        let embedding_dimension: Int
        let vocabulary_size: Int
        let backends: String
    }

    /// `basalt_generate`'s arguments.
    static var generateSchema: JSONValue {
        MCPSchema.object(
            properties: [
                "prompt": MCPSchema.string("User prompt text."),
                "system": MCPSchema.string("Optional system prompt."),
                "max_tokens": MCPSchema.integer("Maximum tokens to generate.", minimum: 1),
                "temperature": MCPSchema.number("Sampling temperature (0 for greedy)."),
                "top_p": MCPSchema.number("Nucleus sampling mass."),
                "top_k": MCPSchema.integer("Sample among the k likeliest tokens.", minimum: 1),
                "min_p": MCPSchema.number("Drop tokens below this share of the likeliest's probability."),
                "presence_penalty": MCPSchema.number("Penalty for any token already present."),
                "frequency_penalty": MCPSchema.number("Penalty growing with a token's count."),
                "repetition_penalty": MCPSchema.number("Multiplicative repetition penalty (1 is none)."),
                "seed": MCPSchema.integer("Random seed, for a reproducible sample.", minimum: 0),
                "stop": MCPSchema.array(items: MCPSchema.string(), "Strings that end the generation."),
                "json_schema": MCPSchema.string("A JSON Schema, as JSON text, the answer must match."),
                "guided_regex": MCPSchema.string("A regex pattern the answer must match byte for byte."),
                "grammar": MCPSchema.string("A GBNF context-free grammar (root ::= ...) the answer must match."),
                "thinking": MCPSchema.string("Whether a reasoning model thinks first.", enum: ["auto", "on", "off"])
            ], required: ["prompt"])
    }

    /// The engine request for a `basalt_generate` call, through the same defaults as the HTTP endpoints.
    static func generationRequest(
        _ args: MCPToolArguments, session: BasaltEngineSession
    ) throws -> BasaltEngineSession.GenerationRequest {
        var turns: [BasaltEngineSession.Turn] = []
        if let system = try args.string("system"), !system.isEmpty {
            turns.append(.init(role: "system", content: system))
        }
        turns.append(.init(role: "user", content: try args.requiredString("prompt")))
        let controls = GenerationControls(
            maxTokens: try args.integer("max_tokens", in: 1 ... Int.max),
            temperature: try args.double("temperature").map(Float.init),
            topP: try args.double("top_p").map(Float.init), topK: try args.integer("top_k", in: 1 ... Int.max),
            minP: try args.double("min_p").map(Float.init),
            presencePenalty: try args.double("presence_penalty").map(Float.init),
            frequencyPenalty: try args.double("frequency_penalty").map(Float.init),
            repetitionPenalty: try args.double("repetition_penalty").map(Float.init),
            seed: try args.integer("seed", in: 0 ... Int.max).map(UInt64.init), stop: try args.strings("stop"),
            jsonSchema: try args.string("json_schema"),
            regexPattern: try args.string("guided_regex"),
            gbnfGrammar: try args.string("grammar"))
        let thinking: BasaltHTTPRouter.Thinking =
            switch try args.string("thinking") {
                case "on": (.enabled, nil)
                case "off": (.disabled, nil)
                default: (.automatic, nil)
            }
        return BasaltHTTPRouter.makeGenerationRequest(
            .turns(turns), controls: controls, thinking: thinking, session: session, profile: nil)
    }

    public static func makeServer(session: BasaltEngineSession) -> MCPServer {
        let tools: [MCPTool] = [
            MCPTool(
                name: "basalt_model_info",
                description: "Returns metadata and active Apple Silicon backends for the loaded Basalt model.",
                schema: MCPSchema.object()),
            MCPTool(
                name: "basalt_generate",
                description: "Generates a completion from the loaded local Apple Silicon LLM.",
                schema: generateSchema),
            MCPTool(
                name: "basalt_embed",
                description: "Computes a normalised dense embedding vector for the input text.",
                schema: MCPSchema.object(
                    properties: ["input": MCPSchema.string("Text to embed.")],
                    required: ["input"]))
        ]

        let config = MCPServerConfiguration(
            name: "basalt-serve",
            version: "1.0.0",
            instructions: "Local Apple Silicon inference server powered by Basalt.")
        return MCPServer(configuration: config, tools: tools) { name, args in
            switch name {
                case "basalt_model_info":
                    let arch = session.architecture
                    let payload = ModelInfoPayload(
                        model: session.modelName,
                        architecture: arch.architecture,
                        layers: arch.layerCount,
                        embedding_dimension: arch.embeddingDimension,
                        vocabulary_size: arch.vocabularySize,
                        backends: session.backendSummary)
                    let bytes = (try? AemiJSON.JSONEncoder().encodeToBytes(payload)) ?? []
                    return .text(String(decoding: bytes, as: UTF8.self))
                case "basalt_generate":
                    do {
                        let result = try await session.generate(try generationRequest(args, session: session))
                        return .text(result.text)
                    } catch {
                        return .error("basalt_generate failed: \(error)")
                    }
                case "basalt_embed":
                    do {
                        let input = try args.requiredString("input")
                        let (vec, _) = try await session.embed(input)
                        let bytes = (try? AemiJSON.JSONEncoder().encodeToBytes(vec)) ?? []
                        return .text(String(decoding: bytes, as: UTF8.self))
                    } catch {
                        return .error("basalt_embed failed: \(error)")
                    }
                default:
                    return .error("unknown tool: \(name)")
            }
        }
    }
}
