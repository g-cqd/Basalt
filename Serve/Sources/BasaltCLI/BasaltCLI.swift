import AemiJSON
import AemiMCP
import BasaltCore
import BasaltEngine
import BasaltFoundationModels
import BasaltServer
import Foundation
import FoundationModels
import HTTPServer
import HTTPTransport

/// Unified Basalt command-line interface for Apple Silicon local inference:
/// - `basalt pull <hf-repo>[:file.gguf]` — pull & cache a GGUF checkpoint from Hugging Face Hub
/// - `basalt --model <path> --prompt <text>` — streams via `FoundationModels.LanguageModelSession`
/// - `basalt --model <path> --prompt <text> --schema <file.json>` — schema-constrained JSON + GaaD
/// - `basalt --model <path> --embed <text>` — prints L2-normalised dense embedding vector
/// - `basalt --model <path> --info` — prints model architecture and active backends as JSON
/// - `basalt --model <path> --serve [--port 8080] [--kv-cache f16|kivi4|kivi2] [--draft-model <path>]`
/// - `basalt --model <path> --mcp` — stdio MCP server
@main
struct BasaltCLI {
    static func main() async {
        do {
            let opts = try CLIOptions.parse(Array(CommandLine.arguments.dropFirst()))
            if opts.showHelp {
                printUsage()
                return
            }
            if let pullSpec = opts.pullSpec {
                try await runPull(spec: pullSpec)
                return
            }
            guard !opts.modelPath.isEmpty || opts.modelDir != nil else {
                writeStderr(
                    "error: --model <path.gguf> or --model-dir <dir> is required (or use `basalt pull <repo>`)\n\n"
                )
                printUsage()
                exit(2)
            }
            if opts.showInfo {
                try await runInfo(opts)
            } else if let text = opts.embedText {
                try await runEmbed(opts, text: text)
            } else if let prompt = opts.prompt {
                try await runPrompt(opts, prompt: prompt)
            } else if opts.mcpStdio {
                try await runMCPStdio(opts)
            } else {
                try await runServe(opts)
            }
        } catch {
            writeStderr("basalt error: \(error)\n")
            exit(1)
        }
    }

    private static func runPull(spec: String) async throws {
        let result = try await HuggingFaceModelPuller.pull(spec: spec) { msg in
            writeStderr("\(msg)\n")
        }
        let status = result.wasCached ? "cached" : "downloaded"
        writeStderr(
            "[\(status)] \(result.repoID):\(result.fileName) (\(result.byteCount) bytes)\n")
        writeStdout("\(result.localURL.path)\n")
    }

    private static func runMCPStdio(_ opts: CLIOptions) async throws {
        let session = try await makeSession(opts)
        let mcp = BasaltMCPServerFactory.makeServer(session: session)
        await MCPStdioServer.serve(mcp)
    }

    private static func runServe(_ opts: CLIOptions) async throws {
        let ssdURL = opts.ssdCacheDir.map { URL(fileURLWithPath: $0, isDirectory: true) }
        let modelDirURL = opts.modelDir.map { URL(fileURLWithPath: $0, isDirectory: true) }
        let session: BasaltEngineSession
        let registry: BasaltModelRegistry
        let serverSampling = makeSamplingDefaults(opts)
        if !opts.modelPath.isEmpty {
            session = try await makeSession(opts)
            registry = BasaltModelRegistry(
                primarySession: session,
                modelDirectory: modelDirURL,
                maxLoadedModels: opts.maxLoadedModels,
                contextCapacity: opts.ctx,
                kvCachePrecision: opts.kvCache,
                slotCount: opts.slots,
                ssdCacheDirectory: ssdURL,
                acceleratorMode: opts.acceleratorMode,
                samplingDefaults: serverSampling,
                lockWeights: opts.lockWeights)
        } else if let modelDirURL {
            registry = BasaltModelRegistry(
                modelDirectory: modelDirURL,
                maxLoadedModels: opts.maxLoadedModels,
                contextCapacity: opts.ctx,
                kvCachePrecision: opts.kvCache,
                slotCount: opts.slots,
                ssdCacheDirectory: ssdURL,
                acceleratorMode: opts.acceleratorMode,
                samplingDefaults: serverSampling,
                lockWeights: opts.lockWeights)
            session = try await registry.session(for: nil).session
        } else {
            throw NSError(
                domain: "BasaltCLI", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No model specified for --serve"])
        }
        let mcp = BasaltMCPServerFactory.makeServer(session: session)
        let responder = BasaltHTTPRouter.makeResponder(
            session: session, mcpServer: mcp, registry: registry)
        let config = TransportConfiguration(
            host: opts.host, port: opts.port, backbone: .recommended)
        let server = HTTPServer(
            transport: try TransportFactory.make(config),
            responder: responder,
            handlerExecution: .concurrent,
            clock: ContinuousClock())
        let draftDesc = session.draftModelName.map { ", draft=\($0)" } ?? ""
        let dflashDesc = session.dflashModelName.map { ", dflash=\($0)" } ?? ""
        let visionDesc = session.visionModelName.map { ", mmproj=\($0)" } ?? ""
        let ssdDesc = opts.ssdCacheDir.map { ", ssd=\($0)" } ?? ""
        writeStderr(
            "basalt listening on http://\(opts.host):\(opts.port) (model=\(session.modelName), kv=\(opts.kvCache.rawValue), slots=\(opts.slots)\(draftDesc)\(dflashDesc)\(visionDesc)\(ssdDesc)\(lockedDescription(session)), backends=\(session.backendSummary))\n"
        )
        try await server.run()
    }

    private static func runInfo(_ opts: CLIOptions) async throws {
        let session = try await makeSession(opts)
        let arch = session.architecture
        struct Info: Encodable {
            let model: String
            let architecture: String
            let layers: Int
            let embedding_dimension: Int
            let vocabulary_size: Int
            let kv_cache: String
            let draft_model: String?
            let dflash_model: String?
            let vision_model: String?
            let accelerator_mode: String
            let backends: String
        }
        let payload = Info(
            model: session.modelName,
            architecture: arch.architecture,
            layers: arch.layerCount,
            embedding_dimension: arch.embeddingDimension,
            vocabulary_size: arch.vocabularySize,
            kv_cache: opts.kvCache.rawValue,
            draft_model: session.draftModelName,
            dflash_model: session.dflashModelName,
            vision_model: session.visionModelName,
            accelerator_mode: session.acceleratorMode.description,
            backends: session.backendSummary)
        let bytes = try AemiJSON.JSONEncoder().encodeToBytes(payload)
        writeStdout(String(decoding: bytes, as: UTF8.self) + "\n")
    }

    private static func runEmbed(_ opts: CLIOptions, text: String) async throws {
        let session = try await makeSession(opts)
        let (vec, _) = try await session.embed(text)
        let bytes = try AemiJSON.JSONEncoder().encodeToBytes(vec)
        writeStdout(String(decoding: bytes, as: UTF8.self) + "\n")
    }

    private static func runPrompt(_ opts: CLIOptions, prompt: String) async throws {
        let needsSessionRoute =
            opts.schemaPath != nil
            || opts.draftModelPath != nil
            || opts.dflashModelPath != nil
            || opts.mmprojPath != nil
            || !opts.imagePaths.isEmpty
            || opts.acceleratorMode != .metal
            || opts.kvCache != .float16
            || opts.topP != nil
            || opts.topK != nil
            || opts.minP != nil
            || opts.repetitionPenalty != 1.0
            || !opts.stopStrings.isEmpty
            || !opts.speculate
            || opts.thinking != .automatic
            || opts.thinkingBudget != nil
            || opts.lockWeights
            // A reasoning model streams its thinking only through the session.
            || (try? ModelInfo.read(url: URL(fileURLWithPath: opts.modelPath)))?.reasoningFormat != nil

        if needsSessionRoute {
            let schema = try opts.schemaPath.map {
                try String(contentsOfFile: $0, encoding: .utf8)
            }
            let session = try await makeSession(opts)
            var messages: [(String, String)] = []
            if let sys = opts.system { messages.append(("system", sys)) }
            messages.append(("user", prompt))
            let req = BasaltEngineSession.GenerationRequest(
                messages: messages,
                maxTokens: opts.maxTokens ?? session.defaultMaxTokens(thinking: opts.thinking, fallback: 256),
                temperature: opts.temperature
                    ?? session.defaultTemperature(thinking: opts.thinking, fallback: 0.0),
                topP: opts.topP,
                topK: opts.topK,
                minP: opts.minP,
                repetitionPenalty: opts.repetitionPenalty,
                seed: opts.seed,
                stopStrings: opts.stopStrings,
                jsonSchema: schema,
                imageSources: opts.imagePaths,
                speculate: opts.speculate,
                thinking: opts.thinking,
                thinkingBudget: opts.thinkingBudget)
            try await streamToTerminal(session: session, request: req, hideThinking: opts.hideThinking)
            return
        }

        let fmModel = BasaltLanguageModel(path: opts.modelPath, contextCapacity: opts.ctx)
        let fmSession: LanguageModelSession =
            if let sys = opts.system {
                LanguageModelSession(model: fmModel, instructions: sys)
            } else {
                LanguageModelSession(model: fmModel)
            }
        let temperature = opts.temperature ?? 0
        let fmOptions = FoundationModels.GenerationOptions(
            samplingMode: temperature <= 0 ? .greedy : nil,
            temperature: temperature > 0 ? Double(temperature) : nil,
            maximumResponseTokens: opts.maxTokens ?? 256)
        var printedCount = 0
        for try await snapshot in fmSession.streamResponse(to: prompt, options: fmOptions) {
            let content = snapshot.content
            if content.count > printedCount {
                writeStdout(String(content.dropFirst(printedCount)))
                printedCount = content.count
            }
        }
        writeStdout("\n")
    }

    private static func makeSamplingDefaults(_ opts: CLIOptions) -> SamplingDefaults? {
        guard
            opts.topK != nil || opts.topP != nil || opts.minP != nil
                || opts.repetitionPenalty != 1.0
        else { return nil }
        return SamplingDefaults(
            topK: opts.topK ?? SamplingDefaults.standard.topK,
            topP: opts.topP ?? SamplingDefaults.standard.topP,
            minP: opts.minP ?? SamplingDefaults.standard.minP,
            repetitionPenalty: opts.repetitionPenalty)
    }

    private static func makeSession(_ opts: CLIOptions) async throws -> BasaltEngineSession {
        try await BasaltEngineSession(
            modelPath: opts.modelPath,
            draftModelPath: opts.draftModelPath,
            dflashModelPath: opts.dflashModelPath,
            mmprojPath: opts.mmprojPath,
            contextCapacity: opts.ctx,
            kvCachePrecision: opts.kvCache,
            slotCount: opts.slots,
            ssdCacheDirectory: opts.ssdCacheDir.map { URL(fileURLWithPath: $0, isDirectory: true) },
            acceleratorMode: opts.acceleratorMode,
            samplingDefaults: makeSamplingDefaults(opts),
            // A server compiles its prefill widths before it listens, not inside its first request's time to first
            // token (about 3 s on a 9B on an M3).
            precompilePrefill: opts.serve || opts.mcpStdio,
            lockWeights: opts.lockWeights)
    }

    private static func printUsage() {
        writeStderr(
            """
            Basalt — Apple Silicon LLM CLI, OpenAI/Anthropic HTTP Server, MCP Server & FoundationModels Provider

            USAGE:
              basalt pull <hf-repo>[:file.gguf]                     Pull & cache a GGUF from Hugging Face Hub
              basalt --model <path.gguf> --prompt <text> [options]  Generate text (streams via FoundationModels)
              basalt --model <path.gguf> --embed <text>             Print L2-normalised dense embedding vector
              basalt --model <path.gguf> --info                     Print model metadata & active backends JSON
              basalt --model <path.gguf> --serve [options]          Start OpenAI + Anthropic HTTP/SSE & /mcp server
              basalt --model <path.gguf> --mcp                      Start stdio Model Context Protocol server

            OPTIONS:
              -m, --model <path>         Path to local GGUF or MLX checkpoint
                  --model-dir <dir>      Directory of models for multi-model LRU hot-swap serving
                  --max-models <int>     Max simultaneously loaded models in --model-dir (default: 2)
                  --ssd-cache <dir>      Cold-SSD KV + RHT-INT8 hybrid boundary prefix cache directory
                  --draft-model <path>   Optional smaller draft GGUF for cross-model speculative decoding
                  --dflash-model <path>  Optional DFlash 2 block-parallel speculative draft model
                  --mmproj <path.gguf>   Optional CLIP/SigLIP multimodal vision projector GGUF
                  --image <path|uri>     Attach an image to --prompt (repeatable, requires --mmproj)
                  --ane-hybrid           Killer Combo: Full fused ANE prefill -> Compiled Metal decode
                  --ane                  Pure ANE end-to-end prefill & decode (0% GPU usage)
                  --ane-prefill          Per-layer ANE FFN prefill offload (auto-chunked)
                  --ane-split <0.1..0.9> Splash-style channel-split GPU + ANE FFN prefill (e.g. 0.625)
                  --ane-chunk <int>      Fixed ANE prefill chunk width (default: 256)
                  --kv-cache <mode>      KV cache precision: f16 (default), f32, kivi4, kivi2
                  --ctx <int>            KV cache context capacity (default: 4096)
                  --slots <int>          LRU KV prefix-cache slot count (default: 4)
              -n, --max-tokens <int>     Maximum generated tokens (default: 256; 8192 when thinking)
              -t, --temperature <float>  Sampling temperature (0 = greedy + lossless speculation;
                                         default 0, or 0.6 when thinking)
              --think / --no-think       Make a reasoning model think, or answer directly
              --thinking-budget <int>    Most reasoning tokens before the model must answer
              --hide-thinking            Print only the answer (reasoning goes to stderr otherwise)
              --mlock                    Lock the model's weights in memory so a busy machine cannot evict them
                                         between tokens (counts against vm.user_wire_limit)
                  --top-p <float>        Nucleus sampling threshold
                  --top-k <int>          Top-k sampling cutoff
                  --min-p <float>        Min-p sampling cutoff
                  --repeat-penalty <f>   Multiplicative repetition penalty (default: 1.0)
                  --seed <uint64>        PRNG seed for reproducible sampling
                  --stop <string>        Stop sequence (may be specified multiple times)
                  --no-speculate         Disable speculative decoding
              -s, --system <text>        System prompt / instructions
                  --schema <file.json>   JSON Schema file for grammar-constrained generation (+ GaaD)
                  --host <addr>          Server bind host (default: 127.0.0.1)
              -p, --port <uint16>        Server bind port (default: 8080)

            """)
    }

    /// `, weights locked 6.64 GB` when the session locked its weights, else nothing.
    static func lockedDescription(_ session: BasaltEngineSession) -> String {
        guard session.lockedWeightBytes > 0 else { return "" }
        let gigabytes = Double(session.lockedWeightBytes) / 1e9
        let text = gigabytes.formatted(.number.precision(.fractionLength(2)).locale(Locale(identifier: "en_US_POSIX")))
        return ", weights locked \(text) GB"
    }

    static func writeStdout(_ text: String) {
        if let data = text.data(using: .utf8) { FileHandle.standardOutput.write(data) }
    }

    static func writeStderr(_ text: String) {
        if let data = text.data(using: .utf8) { FileHandle.standardError.write(data) }
    }
}

extension BasaltCLI {
    /// The answer to stdout, the reasoning to stderr — dimmed on a terminal — so redirecting stdout keeps
    /// only the answer.
    static func streamToTerminal(
        session: BasaltEngineSession, request: BasaltEngineSession.GenerationRequest, hideThinking: Bool
    ) async throws {
        let dim = isatty(STDERR_FILENO) != 0
        var reasoning = false
        for try await event in session.streamGenerate(request) {
            if !event.reasoning.isEmpty, !hideThinking {
                if !reasoning { writeStderr(dim ? "\u{1B}[2m" : "") }
                reasoning = true
                writeStderr(event.reasoning)
            }
            if !event.piece.isEmpty {
                if reasoning { writeStderr(dim ? "\u{1B}[0m\n\n" : "\n\n") }
                reasoning = false
                writeStdout(event.piece)
            }
        }
        if reasoning { writeStderr(dim ? "\u{1B}[0m\n" : "\n") }
        writeStdout("\n")
    }
}
