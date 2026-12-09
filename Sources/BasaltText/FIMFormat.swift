public import BasaltCore

/// Fill-in-the-middle (FIM / code infill) special token IDs detected from GGUF metadata or well-known model vocabularies.
public struct FIMFormat: Sendable, Equatable {
    public let prefixTokenID: Int
    public let suffixTokenID: Int
    public let middleTokenID: Int

    public init(prefixTokenID: Int, suffixTokenID: Int, middleTokenID: Int) {
        self.prefixTokenID = prefixTokenID
        self.suffixTokenID = suffixTokenID
        self.middleTokenID = middleTokenID
    }

    private static let knownTriples: [(prefix: String, suffix: String, middle: String)] = [
        ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
        ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
        ("▁<PRE>", "▁<SUF>", "▁<MID>"),
        ("[PREFIX]", "[SUFFIX]", "[MIDDLE]")
    ]

    /// Detects FIM tokens from GGUF metadata keys first, then falls back to known vocabulary markers.
    public static func detect(
        metadata: ModelMetadata, tokenID: (String) -> Int?
    ) -> FIMFormat? {
        let pre =
            metadata["tokenizer.ggml.prefix_token_id"]?.intValue
            ?? metadata["tokenizer.ggml.fim_pre_token_id"]?.intValue
        let suf =
            metadata["tokenizer.ggml.suffix_token_id"]?.intValue
            ?? metadata["tokenizer.ggml.fim_suf_token_id"]?.intValue
        let mid =
            metadata["tokenizer.ggml.middle_token_id"]?.intValue
            ?? metadata["tokenizer.ggml.fim_mid_token_id"]?.intValue
        if let pre, let suf, let mid {
            return FIMFormat(prefixTokenID: pre, suffixTokenID: suf, middleTokenID: mid)
        }
        for triple in knownTriples {
            if let p = tokenID(triple.prefix), let s = tokenID(triple.suffix), let m = tokenID(triple.middle) {
                return FIMFormat(prefixTokenID: p, suffixTokenID: s, middleTokenID: m)
            }
        }
        return nil
    }

    /// Encodes a prefix + suffix pair into PSM (default) or SPM token IDs.
    public func encode(
        prefix: String, suffix: String, tokenizer: GGUFTokenizer, spm: Bool = false
    ) -> [Int] {
        var ids: [Int] = []
        if tokenizer.addsBOSToken, let bos = tokenizer.bosToken { ids.append(bos) }
        let preTokens = tokenizer.encode(prefix, addBOS: false)
        let sufTokens = tokenizer.encode(suffix, addBOS: false)
        if spm {
            ids.append(prefixTokenID)
            ids.append(suffixTokenID)
            ids.append(contentsOf: sufTokens)
            ids.append(middleTokenID)
            ids.append(contentsOf: preTokens)
        } else {
            ids.append(prefixTokenID)
            ids.append(contentsOf: preTokens)
            ids.append(suffixTokenID)
            ids.append(contentsOf: sufTokens)
            ids.append(middleTokenID)
        }
        return ids
    }
}
