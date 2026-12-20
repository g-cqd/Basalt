import AemiJSON
import AemiMCP
import BasaltCore
import BasaltEngine
import BasaltFormats
import BasaltServer
import BasaltSilicon
import Foundation
import HTTPServer
import HTTPTransport

#if canImport(FoundationModels, _version: 2)
    import BasaltFoundationModels
    import FoundationModels
#endif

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
        let session = try await makeSession(opts, precompilePrefill: true)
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
            session = try await makeSession(opts, precompilePrefill: true)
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
                precompilePrefill: true,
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
                precompilePrefill: true,
                lockWeights: opts.lockWeights)
            session = try await registry.session(for: nil).session
        } else {
            throw NSError(
                domain: "BasaltCLI", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No model specified for --serve"])
        }
        let mcp = BasaltMCPServerFactory.makeServer(session: session)
        let responder = BasaltHTTPRouter.makeResponder(
            session: session, mcpServer: mcp, registry: registry,
            apiKey: opts.apiKey, allowedOrigins: opts.corsOrigins)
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
        var useFoundationModels =
            !opts.requiresEngineSession
            // A reasoning model streams its thinking only through the session.
            && (try? ModelInfo.read(url: URL(fileURLWithPath: opts.modelPath)))?.reasoningFormat == nil
        #if canImport(FoundationModels, _version: 2)
            if useFoundationModels, #available(macOS 27.0, *) {
                try await runFoundationModelsPrompt(opts, prompt: prompt)
                return
            }
        #endif
        useFoundationModels = false
        _ = useFoundationModels
        let schema = try opts.schemaPath.map {
            try String(contentsOfFile: $0, encoding: .utf8)
        }
        let gbnf = try opts.grammarPath.map {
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
            typicalP: opts.typicalP,
            topNSigma: opts.topNSigma,
            presencePenalty: opts.presencePenalty,
            frequencyPenalty: opts.frequencyPenalty,
            repetitionPenalty: opts.repetitionPenalty,
            dryMultiplier: opts.dryMultiplier,
            dryBase: opts.dryBase,
            dryAllowedLength: opts.dryAllowedLength,
            seed: opts.seed,
            stopStrings: opts.stopStrings,
            jsonSchema: schema,
            regexPattern: opts.regexPattern,
            gbnfGrammar: gbnf,
            imageSources: opts.imagePaths,
            speculate: opts.speculate,
            thinking: opts.thinking,
            thinkingBudget: opts.thinkingBudget,
            logprobs: opts.logprobs)
        try await streamToTerminal(session: session, request: req, hideThinking: opts.hideThinking)
    }

    #if canImport(FoundationModels, _version: 2)
        @available(macOS 27.0, *)
        private static func runFoundationModelsPrompt(_ opts: CLIOptions, prompt: String) async throws {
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
    #endif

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

    private static func makeSession(
        _ opts: CLIOptions, precompilePrefill: Bool = false
    ) async throws -> BasaltEngineSession {
        var ctx = opts.ctx
        var slots = opts.slots
        if opts.autoFit, !opts.modelPath.isEmpty,
            let rec = try? MemoryAutoFit.hostRecommend(
                modelURL: URL(fileURLWithPath: opts.modelPath), kvPrecision: opts.kvCache,
                requestedCtx: opts.explicitCtx ? opts.ctx : nil,
                requestedSlots: opts.explicitSlots ? opts.slots : nil)
        {
            ctx = rec.contextCapacity
            slots = rec.slotCount
            writeStderr(
                "[basalt] --fit selected ctx=\(ctx) slots=\(slots) (kv~\(rec.estimatedKVBytesPerSlot >> 20) MiB/slot)\n"
            )
        }
        let dflashFactory: DFlash2Model.FeatureEncoderFactory? =
            opts.dflashANE ? makeANEDFlashFactory() : nil
        return try await BasaltEngineSession(
            modelPath: opts.modelPath,
            draftModelPath: opts.draftModelPath,
            dflashModelPath: opts.dflashModelPath,
            dflashFeatureEncoderFactory: dflashFactory,
            mmprojPath: opts.mmprojPath,
            contextCapacity: ctx,
            kvCachePrecision: opts.kvCache,
            slotCount: slots,
            ssdCacheDirectory: opts.ssdCacheDir.map { URL(fileURLWithPath: $0, isDirectory: true) },
            acceleratorMode: opts.acceleratorMode,
            samplingDefaults: makeSamplingDefaults(opts),
            precompilePrefill: precompilePrefill,
            lockWeights: opts.lockWeights,
            loraAdapters: opts.loraSpecs.map(GGUFLoRAAdapter.parseSpec))
    }

    private static func makeANEDFlashFactory() -> DFlash2Model.FeatureEncoderFactory {
        { tapCount, dim, fcRowMajor, normGain, eps in
            let encoder = try ANEDFlash2FeatureEncoder(
                tapCount: tapCount, dimension: dim, spatialWidth: 16, precision: .int8,
                fcWeightsRowMajor: fcRowMajor, encOutputNormGain: normGain, normEpsilon: eps)
            let hook: DFlash2Model.FeatureEncoderHook = { taps, tokenCount throws(EngineError) in
                do {
                    return try encoder.encode(tapInputs: taps, tokenCount: tokenCount)
                } catch {
                    throw EngineError.unsupportedArchitecture(
                        feature: "ane-dflash2", detail: String(describing: error))
                }
            }
            return hook
        }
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
        var logprobs: [TokenLogprobEntry] = []
        for try await event in session.streamGenerate(request) {
            logprobs.append(contentsOf: event.logprobs)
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
        if !logprobs.isEmpty {
            writeStderr("\n[logprobs] \(logprobs.count) tokens:\n")
            let fmt = FloatingPointFormatStyle<Float>.number.precision(.fractionLength(3))
                .locale(Locale(identifier: "en_US_POSIX"))
            for entry in logprobs {
                let lp = entry.logprob.formatted(fmt)
                let alts = entry.top.map { "\($0.text.debugDescription):\($0.logprob.formatted(fmt))" }
                    .joined(separator: ", ")
                writeStderr("  \(entry.text.debugDescription) (\(lp))\(alts.isEmpty ? "" : "  top=[\(alts)]")\n")
            }
        }
        writeStdout("\n")
    }
}
