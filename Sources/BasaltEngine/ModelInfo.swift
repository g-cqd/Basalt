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
    /// Number of blocks that own distinct KV cache slots (accounts for linear-attention layers and `shared_kv_layers`).
    public let kvOwnerLayerCount: Int
    /// Maximum attention key/value head dimension across layers (equals `headDimension` for uniform models).
    public let maxAttentionHeadDimension: Int
    /// `true` when per-layer attention geometry or shared-KV layers require FP16 KV storage in `BasaltEngineSession`.
    public let hasHeterogeneousKV: Bool
    /// Exact per-slot recurrent state bytes for hybrid models (`0` for pure attention models).
    public let recurrentBytesPerSlot: Int64
    /// `true` when the model uses sparse Mixture-of-Experts routing (eligible for `TieredExpertBank`).
    public let isSparseMoE: Bool
    public let recommendedSampling: SamplingDefaults
    /// How the model marks its reasoning, or `nil` when it does not reason.
    public let reasoningFormat: ReasoningFormat?

    public init(
        url: URL,
        name: String,
        format: String,
        architecture: String,
        layerCount: Int,
        embeddingDimension: Int,
        headCount: Int,
        keyValueHeadCount: Int,
        headDimension: Int,
        vocabularySize: Int,
        contextLength: Int,
        parameterCount: Int64,
        quantisation: String,
        chatTemplateFamily: String,
        fileSizeBytes: Int64,
        isHybrid: Bool,
        kvOwnerLayerCount: Int? = nil,
        maxAttentionHeadDimension: Int? = nil,
        hasHeterogeneousKV: Bool = false,
        recurrentBytesPerSlot: Int64 = 0,
        isSparseMoE: Bool = false,
        recommendedSampling: SamplingDefaults,
        reasoningFormat: ReasoningFormat?
    ) {
        self.url = url
        self.name = name
        self.format = format
        self.architecture = architecture
        self.layerCount = layerCount
        self.embeddingDimension = embeddingDimension
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.vocabularySize = vocabularySize
        self.contextLength = contextLength
        self.parameterCount = parameterCount
        self.quantisation = quantisation
        self.chatTemplateFamily = chatTemplateFamily
        self.fileSizeBytes = fileSizeBytes
        self.isHybrid = isHybrid
        self.kvOwnerLayerCount = kvOwnerLayerCount ?? (isHybrid ? Swift.max(1, layerCount / 4) : layerCount)
        self.maxAttentionHeadDimension = maxAttentionHeadDimension ?? headDimension
        self.hasHeterogeneousKV = hasHeterogeneousKV
        self.recurrentBytesPerSlot = recurrentBytesPerSlot
        self.isSparseMoE = isSparseMoE
        self.recommendedSampling = recommendedSampling
        self.reasoningFormat = reasoningFormat
    }

    private struct RawSummary {
        let architecture: ArchitectureMetadata
        let metadata: ModelMetadata
        let format: String
        let parameterCount: Int64
        let dominantQuantisation: String?
        let fileSizeBytes: Int64
        let url: URL
    }

    /// Reads model metadata from a GGUF file (via lightweight header-only scan) or MLX directory header without
    /// compiling kernels, allocating GPU caches, or decoding tens of megabytes of vocabulary arrays.
    public static func read(url: URL) throws(EngineError) -> ModelInfo {
        if GGUFFormat.canLoad(at: url) {
            let header = try GGUFFormat.readHeader(at: url)
            return Self.from(
                RawSummary(
                    architecture: header.architecture,
                    metadata: header.metadata,
                    format: GGUFFormat.formatIdentifier,
                    parameterCount: header.parameterCount,
                    dominantQuantisation: header.dominantQuantisation,
                    fileSizeBytes: header.fileByteCount,
                    url: url
                )
            )
        }
        let loader = ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
        let weights = try loader.load(at: url)
        return from(weights: weights, url: url)
    }

    /// Builds a `ModelInfo` from already-loaded `ModelWeights`.
    public static func from(weights: ModelWeights, url: URL) -> ModelInfo {
        Self.from(
            RawSummary(
                architecture: weights.architecture,
                metadata: weights.metadata,
                format: weights.format,
                parameterCount: Self.countParameters(in: weights),
                dominantQuantisation: Self.detectDominantQuant(in: weights),
                fileSizeBytes: Self.measureFileSize(at: url),
                url: url
            )
        )
    }

    private static func from(_ summary: RawSummary) -> ModelInfo {
        let arch = summary.architecture
        let metadata = summary.metadata
        let url = summary.url
        let format = summary.format
        let parameterCount = summary.parameterCount
        let dominantQuantisation = summary.dominantQuantisation
        let fileSizeBytes = summary.fileSizeBytes
        let displayName =
            metadata["general.name"]?.stringValue
            ?? url.deletingPathExtension().lastPathComponent
        let quant = Self.resolveQuantisationLabel(
            metadata: metadata, url: url, dominant: dominantQuantisation, fallback: format)
        let chatFamily = Self.detectChatTemplateFamily(metadata: metadata, arch: arch.architecture)
        let sharedCount =
            metadata.first(of: ["\(arch.architecture).attention.shared_kv_layers", "num_kv_shared_layers"])?
            .intValue ?? 0
        let kvOwners = sharedCount > 0 ? Swift.max(0, arch.layerCount - sharedCount) : arch.attentionLayerCount()
        let hasHetero = arch.layerAttention != nil || sharedCount > 0
        var maxDim = arch.headDimension
        if let perLayer = arch.layerAttention {
            for geom in perLayer {
                maxDim = Swift.max(maxDim, Swift.max(geom.keyDimension, geom.valueDimension))
            }
        }
        let linearBlocks = arch.layerCount - arch.attentionLayerCount()
        let recurrentBytes: Int64
        if let hybrid = arch.hybrid, linearBlocks > 0 {
            let recShape = RecurrentStateShape(geometry: hybrid.linearAttention, layerCount: linearBlocks)
            recurrentBytes = Int64(recShape.byteCount)
        } else {
            recurrentBytes = 0
        }
        let reasoning = Self.reasoningFormat(of: metadata)
        return ModelInfo(
            url: url,
            name: displayName,
            format: format,
            architecture: arch.architecture,
            layerCount: arch.layerCount,
            embeddingDimension: arch.embeddingDimension,
            headCount: arch.headCount,
            keyValueHeadCount: arch.keyValueHeadCount,
            headDimension: arch.headDimension,
            vocabularySize: arch.vocabularySize,
            contextLength: arch.contextLength,
            parameterCount: parameterCount,
            quantisation: quant,
            chatTemplateFamily: chatFamily,
            fileSizeBytes: fileSizeBytes,
            isHybrid: arch.hybrid != nil,
            kvOwnerLayerCount: kvOwners,
            maxAttentionHeadDimension: maxDim,
            hasHeterogeneousKV: hasHetero,
            recurrentBytesPerSlot: recurrentBytes,
            isSparseMoE: arch.sparsity?.isSparse == true,
            recommendedSampling: SamplingDefaults.recommended(forArchitecture: arch.architecture),
            reasoningFormat: reasoning)
    }

    /// The format the model's template describes, falling back to its vocabulary when it has none.
    static func reasoningFormat(of metadata: ModelMetadata) -> ReasoningFormat? {
        // Consulted only without a template, at most twice: a scan, not a set of the whole vocabulary.
        let tokens = metadata["tokenizer.ggml.tokens"]?.arrayValue ?? []
        return ModelPromptFormat.reasoningFormat(
            chatTemplate: metadata["tokenizer.chat_template"]?.stringValue,
            hasToken: { token in tokens.contains { $0.stringValue == token } })
    }

    static func reasoningFormat(of weights: ModelWeights) -> ReasoningFormat? {
        reasoningFormat(of: weights.metadata)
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
}
