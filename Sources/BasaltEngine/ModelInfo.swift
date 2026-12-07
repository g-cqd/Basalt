public import BasaltCore
import BasaltFormats
import BasaltText
public import Foundation

/// Lightweight model inspection metadata readable directly from a GGUF or MLX checkpoint header
/// **without** compiling Metal/ANE graphs or allocating KV caches.
public struct ModelInfo: Sendable, Equatable {
    /// Memory footprint estimate for loading this checkpoint at a given context capacity & slot count.
    public struct MemoryEstimate: Sendable, Equatable {
        /// On-disk weight bytes mapped into unified memory.
        public let weightBytes: Int64
        /// Estimated KV-cache + recurrent-state bytes per slot.
        public let kvCacheBytesPerSlot: Int64
        /// Total KV-cache bytes across `slotCount` slots.
        public let kvCacheBytesTotal: Int64
        /// Scratch activations & compiled Metal buffer overhead estimate.
        public let overheadBytes: Int64
        /// Total estimated resident working set in bytes.
        public var totalBytes: Int64 { weightBytes + kvCacheBytesTotal + overheadBytes }
    }

    public let url: URL
    public let name: String
    public let format: String
    public let architecture: String
    public let layerCount: Int
    public let embeddingDimension: Int
    public let headCount: Int
    public let keyValueHeadCount: Int
    public let headDimension: Int
    public let vocabularySize: Int
    public let contextLength: Int
    public let parameterCount: Int64
    public let quantisation: String
    public let chatTemplateFamily: String
    public let fileSizeBytes: Int64
    public let isHybrid: Bool
    public let recommendedSampling: SamplingDefaults
    /// How the model marks its reasoning, or `nil` when it does not reason.
    public let reasoningFormat: ReasoningFormat?

    /// Reads model metadata from a GGUF file or MLX directory header without compiling kernels or
    /// allocating GPU caches.
    public static func read(url: URL) throws(EngineError) -> ModelInfo {
        let loader = ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
        let weights = try loader.load(at: url)
        return from(weights: weights, url: url)
    }

    /// Builds a `ModelInfo` from already-loaded `ModelWeights`.
    public static func from(weights: ModelWeights, url: URL) -> ModelInfo {
        let arch = weights.architecture
        let displayName =
            weights.metadata["general.name"]?.stringValue
            ?? url.deletingPathExtension().lastPathComponent
        let fileSize = Self.measureFileSize(at: url)
        let paramCount = Self.countParameters(in: weights)
        let quant = Self.detectQuantisationLabel(weights: weights, url: url)
        let chatFamily = Self.detectChatTemplateFamily(metadata: weights.metadata, arch: arch.architecture)

        return ModelInfo(
            url: url,
            name: displayName,
            format: weights.format,
            architecture: arch.architecture,
            layerCount: arch.layerCount,
            embeddingDimension: arch.embeddingDimension,
            headCount: arch.headCount,
            keyValueHeadCount: arch.keyValueHeadCount,
            headDimension: arch.headDimension,
            vocabularySize: arch.vocabularySize,
            contextLength: arch.contextLength,
            parameterCount: paramCount,
            quantisation: quant,
            chatTemplateFamily: chatFamily,
            fileSizeBytes: fileSize,
            isHybrid: arch.hybrid != nil,
            recommendedSampling: SamplingDefaults.recommended(forArchitecture: arch.architecture),
            reasoningFormat: Self.reasoningFormat(of: weights))
    }

    /// The format the model's template describes, falling back to its vocabulary when it has none.
    static func reasoningFormat(of weights: ModelWeights) -> ReasoningFormat? {
        // Consulted only without a template, at most twice: a scan, not a set of the whole vocabulary.
        let tokens = weights.metadata["tokenizer.ggml.tokens"]?.arrayValue ?? []
        return ModelPromptFormat.reasoningFormat(
            chatTemplate: weights.metadata["tokenizer.chat_template"]?.stringValue,
            hasToken: { token in tokens.contains { $0.stringValue == token } })
    }

    /// Estimates unified-memory residency (weights + KV cache + runtime overhead) for loading this
    /// model at `contextCapacity` with `kvCachePrecision` and `slotCount` concurrent prefix slots.
    public func estimatedMemory(
        contextCapacity: Int = 4096,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 1
    ) -> MemoryEstimate {
        let cap = Swift.max(1, contextCapacity)
        let slots = Int64(Swift.max(1, slotCount))
        let bytesPerElement: Int64 =
            switch kvCachePrecision {
                case .float32: 4
                case .float16: 2
                case .kivi4: 1
                case .kivi2: 1
            }
        let kvLayers: Int64 =
            if isHybrid {
                Int64(Swift.max(1, layerCount / 4))
            } else {
                Int64(layerCount)
            }
        let perSlot =
            kvLayers * 2 * Int64(keyValueHeadCount) * Int64(headDimension) * Int64(cap)
            * bytesPerElement
        let kvTotal = perSlot * slots
        // Activations, logits buffer, and Metal scratch workspace (~64 MiB + 4% of weights).
        let overhead = (64 << 20) + (fileSizeBytes / 25)
        return MemoryEstimate(
            weightBytes: fileSizeBytes,
            kvCacheBytesPerSlot: perSlot,
            kvCacheBytesTotal: kvTotal,
            overheadBytes: overhead)
    }

    private static func countParameters(in weights: ModelWeights) -> Int64 {
        var total: Int64 = 0
        for name in weights.tensorNames {
            if let desc = try? weights.descriptor(of: name) {
                total += Int64(desc.shape.elementCount)
            }
        }
        return total
    }

    private static func detectQuantisationLabel(weights: ModelWeights, url: URL) -> String {
        if let fileType = weights.metadata["general.file_type"]?.intValue,
            let label = Self.ggufFileTypeNames[fileType]
        {
            return label
        }
        if let mlq = Self.inferQuantFromFilename(url.lastPathComponent) {
            return mlq
        }
        // Count the dominant weight tensor quantisation scheme (skipping 1D norm vectors).
        var counts: [String: Int] = [:]
        for name in weights.tensorNames {
            guard let desc = try? weights.descriptor(of: name), desc.shape.dimensions.count >= 2
            else { continue }
            let label = String(describing: desc.quantisation)
            counts[label, default: 0] += desc.shape.elementCount
        }
        return counts.max(by: { $0.value < $1.value })?.key ?? weights.format
    }

    private static func detectChatTemplateFamily(metadata: ModelMetadata, arch: String) -> String {
        if let tokens = metadata["tokenizer.ggml.tokens"]?.stringArrayValue {
            let set = Set(tokens.prefix(256)).union(tokens.suffix(128))
            if set.contains("<|turn>"), set.contains("<turn|>") { return "gemma4" }
            if set.contains("<start_of_turn>"), set.contains("<end_of_turn>") { return "gemma" }
            if set.contains("<|im_start|>"), set.contains("<|im_end|>") { return "chatml" }
            if set.contains("<|start_header_id|>"), set.contains("<|eot_id|>") { return "llama3" }
        }
        if let tmpl = metadata["tokenizer.chat_template"]?.stringValue {
            if tmpl.contains("<|turn>") { return "gemma4" }
            if tmpl.contains("<start_of_turn>") { return "gemma" }
            if tmpl.contains("<|im_start|>") { return "chatml" }
            if tmpl.contains("<|start_header_id|>") { return "llama3" }
        }
        let lower = arch.lowercased()
        if lower.hasPrefix("gemma4") { return "gemma4" }
        if lower.hasPrefix("gemma") { return "gemma" }
        if lower.hasPrefix("qwen") { return "chatml" }
        return "plain"
    }

    private static func measureFileSize(at url: URL) -> Int64 {
        var isDir: ObjCBool = false
        guard unsafe FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
            return 0
        }
        if !isDir.boolValue {
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            return (attrs?[.size] as? Int64) ?? 0
        }
        guard
            let children = try? FileManager.default.contentsOfDirectory(
                at: url, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles])
        else { return 0 }
        return children.reduce(Int64(0)) { acc, child in
            let size = (try? child.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return acc + Int64(size)
        }
    }

    private static func inferQuantFromFilename(_ name: String) -> String? {
        let upper = name.uppercased()
        let known = [
            "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S",
            "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0",
            "Q3_K_M", "Q3_K_S", "Q2_K", "BF16", "F16", "FP16", "F32"
        ]
        for tag in known where upper.contains(tag) { return tag }
        return nil
    }

    private static let ggufFileTypeNames: [Int: String] = [
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
        10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
        16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 22: "IQ3_XXS",
        23: "IQ1_S", 24: "IQ4_NL", 25: "IQ3_S", 26: "IQ3_M", 27: "IQ2_S", 28: "IQ2_M",
        29: "IQ4_XS", 32: "BF16"
    ]
}
