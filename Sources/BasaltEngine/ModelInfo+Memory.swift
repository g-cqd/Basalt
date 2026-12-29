import BasaltCore
import Foundation

extension ModelInfo {
    /// Estimates unified-memory residency (weights + exact KV cache + recurrent state + runtime overhead)
    /// aligned with `BasaltEngineSession.effectiveKVStorage` and `KeyValueCacheShape` so `MemoryAutoFit`
    /// never recommends a capacity that fails with `cacheBudgetExceeded`.
    public func estimatedMemory(
        contextCapacity: Int = 4096,
        kvCachePrecision: KVCachePrecision = .float16,
        slotCount: Int = 1
    ) -> MemoryEstimate {
        let cap = Swift.max(1, contextCapacity)
        let slots = Int64(Swift.max(1, slotCount))
        let effectiveStorage: QuantisationScheme
        if hasHeterogeneousKV,
            kvCachePrecision == .kivi4 || kvCachePrecision == .kivi2
                || kvCachePrecision == .tq4 || kvCachePrecision == .tq2
        {
            effectiveStorage = .none(.float16)
        } else {
            effectiveStorage = kvCachePrecision.storage
        }
        let kvLayers = Swift.max(1, kvOwnerLayerCount)
        let effDim = Swift.max(1, maxAttentionHeadDimension)
        let perTokenElements = 2 * kvLayers * Swift.max(1, keyValueHeadCount) * effDim
        let perTokenBytes: Int64
        if let exact = try? effectiveStorage.byteCount(forElements: perTokenElements) {
            perTokenBytes = Int64(exact)
        } else {
            let bpe: Int64 = kvCachePrecision == .float32 ? 4 : 2
            perTokenBytes = Int64(perTokenElements) * bpe
        }
        let perSlot = perTokenBytes * Int64(cap) + recurrentBytesPerSlot
        let kvTotal = perSlot * slots
        let overhead = (64 << 20) + (fileSizeBytes / 25)
        return MemoryEstimate(
            weightBytes: fileSizeBytes,
            kvCacheBytesPerSlot: perSlot,
            kvCacheBytesTotal: kvTotal,
            overheadBytes: overhead)
    }

    static func resolveQuantisationLabel(
        metadata: ModelMetadata, url: URL, dominant: String?, fallback: String
    ) -> String {
        if let fileType = metadata["general.file_type"]?.intValue,
            let label = Self.ggufFileTypeNames[fileType]
        {
            return label
        }
        if let mlq = Self.inferQuantFromFilename(url.lastPathComponent) {
            return mlq
        }
        return dominant ?? fallback
    }

    static func detectDominantQuant(in weights: ModelWeights) -> String? {
        var counts: [String: Int] = [:]
        for name in weights.tensorNames {
            guard let desc = try? weights.descriptor(of: name), desc.shape.dimensions.count >= 2
            else { continue }
            let label = String(describing: desc.quantisation)
            counts[label, default: 0] += desc.shape.elementCount
        }
        return counts.max(by: { $0.value < $1.value })?.key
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
