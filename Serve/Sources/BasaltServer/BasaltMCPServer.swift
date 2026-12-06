import AemiJSON
public import AemiMCP
import BasaltCore
import BasaltEngine
import Foundation

/// Model Context Protocol (`AemiMCP`) server exposing Basalt inference as native MCP tools:
/// - `basalt_model_info`: architecture, layers, heads, vocabulary size, active compute backends
/// - `basalt_generate`: local LLM text generation with optional system prompt, max_tokens & temperature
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

    public static func makeServer(session: BasaltEngineSession) -> MCPServer {
        let tools: [MCPTool] = [
            MCPTool(
                name: "basalt_model_info",
                description: "Returns metadata and active Apple Silicon backends for the loaded Basalt model.",
                schema: MCPSchema.object()),
            MCPTool(
                name: "basalt_generate",
                description: "Generates a completion from the loaded local Apple Silicon LLM.",
                schema: MCPSchema.object(
                    properties: [
                        "prompt": MCPSchema.string("User prompt text."),
                        "system": MCPSchema.string("Optional system prompt."),
                        "max_tokens": MCPSchema.integer("Maximum tokens to generate.", minimum: 1, maximum: 2048),
                        "temperature": MCPSchema.number("Sampling temperature (0 for greedy).")
                    ],
                    required: ["prompt"])),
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
                        let prompt = try args.requiredString("prompt")
                        let system = try args.string("system")
                        let maxTokens = try args.integer("max_tokens", in: 1 ... 2048) ?? 64
                        let temp = Float(try args.double("temperature") ?? 0.0)
                        var messages: [(String, String)] = []
                        if let system, !system.isEmpty { messages.append(("system", system)) }
                        messages.append(("user", prompt))
                        let req = BasaltEngineSession.GenerationRequest(
                            messages: messages, maxTokens: maxTokens, temperature: temp)
                        let result = try await session.generate(req)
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
