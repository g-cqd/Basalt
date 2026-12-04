import AemiHTTP
import AemiJSON
import AemiMCP
import BasaltCore
import BasaltFoundationModels
import BasaltServer
import Foundation
import FoundationModels
import HTTPServer
import HTTPTransport

/// `basalt` — unified CLI for local Apple Silicon LLM inference, embeddings, model inspection,
/// OpenAI-compatible HTTP/SSE serving (`--serve`, delegated to `AemiHTTP`), and Model Context
/// Protocol serving (`--mcp` stdio or `/mcp` Streamable HTTP via `AemiMCP`).
///
/// Usage:
///   basalt --model <path.gguf> --prompt "Hello" [--system "..."] [--max-tokens 128] [--temperature 0] [--schema <file.json>]
///   basalt --model <path.gguf> --embed "Apple Silicon"
///   basalt --model <path.gguf> --info
///   basalt --model <path.gguf> --serve [--host 127.0.0.1] [--port 8080] [--ctx 2048]
///   basalt --model <path.gguf> --mcp [--ctx 2048]
@main
enum BasaltCLI {
    private struct Options {
        let modelPath: String
        let prompt: String?
        let system: String?
        let schemaPath: String?
        let embedText: String?
        let info: Bool
        let serve: Bool
        let mcpStdio: Bool
        let host: String
        let port: UInt16
        let ctx: Int
        let maxTokens: Int
        let temperature: Float
    }

    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.contains("--help") || args.contains("-h") || args.isEmpty {
            writeStderr(usageText)
            return
        }
        guard let opts = parseOptions(args) else {
            writeStderr("error: --model <path.gguf> is required\n\n\(usageText)")
            exit(2)
        }

        if opts.serve || opts.mcpStdio {
            try await runServer(opts)
        } else if opts.info {
            try await runInfo(opts)
        } else if let embed = opts.embedText {
            try await runEmbed(embed, opts: opts)
        } else {
            try await runPrompt(opts)
        }
    }

    private static func runServer(_ opts: Options) async throws {
        let session = try await BasaltEngineSession(
            modelPath: opts.modelPath, contextCapacity: opts.ctx)
        let mcpServer = BasaltMCPServerFactory.makeServer(session: session)
        if opts.mcpStdio {
            await MCPStdioServer.serve(mcpServer)
            return
        }
        let responder = BasaltHTTPRouter.makeResponder(session: session, mcpServer: mcpServer)
        let config = TransportConfiguration(host: opts.host, port: opts.port, backbone: .recommended)
        let server = HTTPServer(
            transport: try TransportFactory.make(config),
            responder: responder,
            handlerExecution: .concurrent,
            clock: ContinuousClock())
        writeStderr(
            "basalt listening on http://\(opts.host):\(opts.port) (model=\(session.modelName), backends=\(session.backendSummary))\n"
        )
        try await server.run()
    }

    private static func runInfo(_ opts: Options) async throws {
        let session = try await BasaltEngineSession(
            modelPath: opts.modelPath, contextCapacity: opts.ctx)
        let arch = session.architecture
        struct Info: Encodable {
            let model: String
            let architecture: String
            let layers: Int
            let embedding_dimension: Int
            let vocabulary_size: Int
            let backends: String
        }
        let payload = Info(
            model: session.modelName,
            architecture: arch.architecture,
            layers: arch.layerCount,
            embedding_dimension: arch.embeddingDimension,
            vocabulary_size: arch.vocabularySize,
            backends: session.backendSummary)
        let bytes = try AemiJSON.JSONEncoder().encodeToBytes(payload)
        writeStdout(String(decoding: bytes, as: UTF8.self) + "\n")
    }

    private static func runEmbed(_ text: String, opts: Options) async throws {
        let session = try await BasaltEngineSession(
            modelPath: opts.modelPath, contextCapacity: opts.ctx)
        let (vec, _) = try await session.embed(text)
        let bytes = try AemiJSON.JSONEncoder().encodeToBytes(vec)
        writeStdout(String(decoding: bytes, as: UTF8.self) + "\n")
    }

    private static func runPrompt(_ opts: Options) async throws {
        let promptText: String
        if let explicit = opts.prompt {
            promptText = explicit
        } else {
            let stdinData = FileHandle.standardInput.readDataToEndOfFile()
            promptText = String(decoding: stdinData, as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !promptText.isEmpty else {
            writeStderr("error: pass --prompt <text> or pipe a prompt on stdin\n")
            exit(2)
        }

        if let schemaPath = opts.schemaPath {
            let schema = try String(contentsOfFile: schemaPath, encoding: .utf8)
            let session = try await BasaltEngineSession(
                modelPath: opts.modelPath, contextCapacity: opts.ctx)
            var messages: [(String, String)] = []
            if let sys = opts.system { messages.append(("system", sys)) }
            messages.append(("user", promptText))
            let req = BasaltEngineSession.GenerationRequest(
                messages: messages, maxTokens: opts.maxTokens,
                temperature: opts.temperature, jsonSchema: schema)
            let result = try await session.generate(req)
            writeStdout(result.text + "\n")
            return
        }

        // Default text generation runs directly through Apple's `FoundationModels.LanguageModelSession`
        // backed by `BasaltLanguageModel`!
        let fmModel = BasaltLanguageModel(path: opts.modelPath, contextCapacity: opts.ctx)
        let fmSession: LanguageModelSession
        if let system = opts.system {
            fmSession = LanguageModelSession(model: fmModel, instructions: system)
        } else {
            fmSession = LanguageModelSession(model: fmModel)
        }
        let fmOptions = FoundationModels.GenerationOptions(
            samplingMode: opts.temperature <= 0 ? .greedy : nil,
            temperature: opts.temperature > 0 ? Double(opts.temperature) : nil,
            maximumResponseTokens: opts.maxTokens)

        let stream = fmSession.streamResponse(to: promptText, options: fmOptions)
        var printedCount = 0
        for try await snapshot in stream {
            let content = snapshot.content
            if content.count > printedCount {
                let delta = String(content.dropFirst(printedCount))
                writeStdout(delta)
                printedCount = content.count
            }
        }
        writeStdout("\n")
    }

    private static func parseOptions(_ args: [String]) -> Options? {
        guard let modelPath = argument("--model", in: args) ?? argument("-m", in: args) else {
            return nil
        }
        return Options(
            modelPath: modelPath,
            prompt: argument("--prompt", in: args) ?? argument("-p", in: args),
            system: argument("--system", in: args),
            schemaPath: argument("--schema", in: args),
            embedText: argument("--embed", in: args),
            info: args.contains("--info"),
            serve: args.contains("--serve"),
            mcpStdio: args.contains("--mcp"),
            host: argument("--host", in: args) ?? "127.0.0.1",
            port: UInt16(argument("--port", in: args) ?? "8080") ?? 8080,
            ctx: Int(argument("--ctx", in: args) ?? "2048") ?? 2048,
            maxTokens: Int(argument("--max-tokens", in: args) ?? "128") ?? 128,
            temperature: Float(argument("--temperature", in: args) ?? "0") ?? 0)
    }

    private static func argument(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    private static func writeStdout(_ text: String) {
        try? FileHandle.standardOutput.write(contentsOf: Data(text.utf8))
    }

    private static func writeStderr(_ text: String) {
        try? FileHandle.standardError.write(contentsOf: Data(text.utf8))
    }

    private static let usageText = """
        basalt — Apple Silicon local LLM engine, FoundationModels provider & OpenAI/MCP server

        Usage:
          basalt --model <path.gguf> --prompt "<text>" [--system "<text>"] [--max-tokens 128] [--temperature 0] [--schema <schema.json>]
          basalt --model <path.gguf> --embed "<text>"
          basalt --model <path.gguf> --info
          basalt --model <path.gguf> --serve [--host 127.0.0.1] [--port 8080] [--ctx 2048]
          basalt --model <path.gguf> --mcp [--ctx 2048]

        """
}
