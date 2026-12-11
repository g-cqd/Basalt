import BasaltEngine
import BasaltServer
import Foundation

struct CLIOptions {
    var pullSpec: String?
    var modelPath = ""
    var modelDir: String?
    var ssdCacheDir: String?
    var draftModelPath: String?
    var dflashModelPath: String?
    var dflashANE = false
    var mmprojPath: String?
    var loraSpecs: [String] = []
    var imagePaths: [String] = []
    var aneHybrid = false
    var anePure = false
    var anePrefill = false
    var aneSplitShare: Double?
    var aneChunkWidth = 256
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var apiKey: String? = ProcessInfo.processInfo.environment["BASALT_API_KEY"]
    var corsOrigins: [String] = []
    var ctx = 4096
    var slots = 4
    var explicitCtx = false
    var explicitSlots = false
    var autoFit = false
    var maxLoadedModels = 2
    var kvCache: KVCachePrecision = .float16
    /// `nil`: 256, or the thinking default when the model thinks.
    var maxTokens: Int?
    /// `nil`: greedy, or the thinking default when the model thinks.
    var temperature: Float?
    var thinking: BasaltEngineSession.ThinkingMode = .automatic
    var thinkingBudget: Int?
    var hideThinking = false
    /// Lock the model file in memory (`mlock`) so a busy machine cannot evict weights between tokens.
    var lockWeights = false
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var typicalP: Float?
    var topNSigma: Float?
    var presencePenalty: Float = 0.0
    var frequencyPenalty: Float = 0.0
    var repetitionPenalty: Float = 1.0
    var dryMultiplier: Float = 0.0
    var dryBase: Float = 1.75
    var dryAllowedLength: Int = 2
    var logprobs: Int?
    var seed: UInt64 = 0
    var stopStrings: [String] = []
    var speculate = true
    var system: String?
    var prompt: String?
    var schemaPath: String?
    var regexPattern: String?
    var grammarPath: String?
    var embedText: String?
    var serve = false
    var mcpStdio = false
    var showInfo = false
    var showHelp = false

    var acceleratorMode: AcceleratorMode {
        if aneHybrid {
            return .aneHybrid(chunkWidth: aneChunkWidth)
        }
        if anePure {
            return .ane(chunkWidth: aneChunkWidth)
        }
        if let share = aneSplitShare {
            return .aneChannelSplit(aneShare: share, chunkWidth: aneChunkWidth)
        }
        if anePrefill {
            return .anePrefill(chunkWidth: aneChunkWidth)
        }
        return .metal
    }

    static func parse(_ args: [String]) throws -> CLIOptions {
        var opts = CLIOptions()
        if let first = args.first, first == "pull" {
            guard args.count >= 2 else {
                throw NSError(
                    domain: "BasaltCLI", code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "Missing spec after `pull`"])
            }
            opts.pullSpec = args[1]
            return opts
        }
        var index = 0
        while index < args.count {
            index = try opts.consumeArgument(args, at: index)
        }
        return opts
    }

    private mutating func consumeArgument(_ args: [String], at index: Int) throws -> Int {
        let arg = args[index]
        if consumeFlag(arg) { return index + 1 }
        if try consumeValueOption(arg, value: index + 1 < args.count ? args[index + 1] : nil) {
            return index + 2
        }
        if modelPath.isEmpty, !arg.hasPrefix("-") { modelPath = arg }
        return index + 1
    }

    private mutating func consumeFlag(_ arg: String) -> Bool {
        switch arg {
            case "--ane-hybrid": aneHybrid = true
            case "--ane": anePure = true
            case "--ane-prefill": anePrefill = true
            case "--dflash-ane": dflashANE = true
            case "--no-speculate": speculate = false
            case "--think": thinking = .enabled
            case "--no-think": thinking = .disabled
            case "--hide-thinking": hideThinking = true
            case "--mlock": lockWeights = true
            case "--serve": serve = true
            case "--mcp": mcpStdio = true
            case "--info": showInfo = true
            case "--help", "-h": showHelp = true
            default: return false
        }
        return true
    }

    private mutating func consumeValueOption(_ arg: String, value: String?) throws -> Bool {
        if consumeSamplingOption(arg, value: value) { return true }
        switch arg {
            case "--model", "-m": modelPath = value ?? ""
            case "--model-dir": modelDir = value
            case "--ssd-cache": ssdCacheDir = value
            case "--draft-model": draftModelPath = value
            case "--dflash-model": dflashModelPath = value
            case "--mmproj": mmprojPath = value
            case "--lora": if let v = value, !v.isEmpty { loraSpecs.append(v) }
            case "--image": if let v = value { imagePaths.append(v) }
            case "--ane-split":
                if let v = value.flatMap(Double.init) {
                    aneSplitShare = Swift.max(0.1, Swift.min(0.9, v))
                }
            case "--ane-chunk":
                if let v = value.flatMap(Int.init) { aneChunkWidth = Swift.max(8, v) }
            case "--max-models": if let v = value.flatMap(Int.init) { maxLoadedModels = Swift.max(1, v) }
            case "--host": if let v = value { host = v }
            case "--port", "-p": if let v = value.flatMap(UInt16.init) { port = v }
            case "--api-key": if let v = value, !v.isEmpty { apiKey = v }
            case "--cors-origin": if let v = value, !v.isEmpty { corsOrigins.append(v) }
            case "--ctx":
                if let v = value.flatMap(Int.init) {
                    ctx = v
                    explicitCtx = true
                }
            case "--slots":
                if let v = value.flatMap(Int.init) {
                    slots = Swift.max(1, v)
                    explicitSlots = true
                }
            case "--fit": autoFit = true
            case "--kv-cache":
                guard let raw = value, let prec = KVCachePrecision(rawValue: raw) else {
                    throw NSError(
                        domain: "BasaltCLI", code: 2,
                        userInfo: [
                            NSLocalizedDescriptionKey:
                                "Invalid --kv-cache value. Expected: f16, f32, kivi4, kivi2, tq4, tq2."
                        ])
                }
                kvCache = prec
            case "--system", "-s": system = value
            case "--prompt": prompt = value
            case "--schema": schemaPath = value
            case "--regex": regexPattern = value
            case "--grammar": grammarPath = value
            case "--embed": embedText = value
            default: return false
        }
        return true
    }

    private mutating func consumeSamplingOption(_ arg: String, value: String?) -> Bool {
        switch arg {
            case "--max-tokens", "-n": if let v = value.flatMap(Int.init) { maxTokens = v }
            case "--temperature", "-t": if let v = value.flatMap(Float.init) { temperature = v }
            case "--top-p": topP = value.flatMap(Float.init)
            case "--top-k": topK = value.flatMap(Int.init)
            case "--min-p": minP = value.flatMap(Float.init)
            case "--typical-p": typicalP = value.flatMap(Float.init)
            case "--top-n-sigma": topNSigma = value.flatMap(Float.init)
            case "--presence-penalty": if let v = value.flatMap(Float.init) { presencePenalty = v }
            case "--frequency-penalty": if let v = value.flatMap(Float.init) { frequencyPenalty = v }
            case "--repeat-penalty": if let v = value.flatMap(Float.init) { repetitionPenalty = v }
            case "--dry-multiplier": if let v = value.flatMap(Float.init) { dryMultiplier = v }
            case "--dry-base": if let v = value.flatMap(Float.init) { dryBase = v }
            case "--dry-allowed-length": if let v = value.flatMap(Int.init) { dryAllowedLength = v }
            case "--logprobs": if let v = value.flatMap(Int.init) { logprobs = Swift.min(20, Swift.max(0, v)) }
            case "--seed": if let v = value.flatMap(UInt64.init) { seed = v }
            case "--stop": if let v = value { stopStrings.append(v) }
            case "--thinking-budget": thinkingBudget = value.flatMap(Int.init)
            default: return false
        }
        return true
    }

    /// Whether `--prompt` uses controls outside `FoundationModels.GenerationOptions` and must route via
    /// `BasaltEngineSession`.
    var requiresEngineSession: Bool {
        schemaPath != nil || regexPattern != nil || grammarPath != nil || !loraSpecs.isEmpty || draftModelPath != nil
            || dflashModelPath != nil || mmprojPath != nil
            || !imagePaths.isEmpty || acceleratorMode != .metal || kvCache != .float16 || topP != nil || topK != nil
            || minP != nil || typicalP != nil || topNSigma != nil || presencePenalty != 0.0 || frequencyPenalty != 0.0
            || repetitionPenalty != 1.0 || dryMultiplier != 0.0 || logprobs != nil || seed != 0
            || !stopStrings.isEmpty || !speculate || thinking != .automatic || thinkingBudget != nil || lockWeights
    }
}
