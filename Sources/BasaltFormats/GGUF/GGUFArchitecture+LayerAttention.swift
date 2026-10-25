import BasaltCore

extension GGUFArchitecture {
    /// Global lengths are the unsuffixed Gemma fields; *_swa lengths belong only to true pattern entries.
    /// A geometry array is materialised only from an already supplied layer array, never a scalar count
    /// from an untrusted tiny header. No cache, mask, rotary table or shared-KV execution is created here.
    static func layerAttention(
        metadata: ModelMetadata, family: String, blocks: (total: Int, trunk: Int),
        heads: Int, kv: GGUFIntegerField, dimensions: (key: Int, rotary: Int)
    ) throws(EngineError) -> [AttentionLayerGeometry]? {
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }
        let value = try GGUFIntegerField.scalar(metadata, key: key("attention.value_length"), fallback: dimensions.key)
        let localKey = try GGUFIntegerField.scalar(
            metadata, key: key("attention.key_length_swa"), fallback: dimensions.key)
        if localKey != dimensions.key,
            metadata[key("attention.value_length_swa")] == nil || metadata[key("rope.dimension_count_swa")] == nil
        {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer attention geometry",
                detail: "a different local key width requires explicit local value and rotary widths")
        }
        let localValue = try GGUFIntegerField.scalar(
            metadata, key: key("attention.value_length_swa"),
            fallback: metadata[key("attention.key_length_swa")] == nil ? value : localKey)
        let localRotary = try GGUFIntegerField.scalar(
            metadata, key: key("rope.dimension_count_swa"), fallback: dimensions.rotary)
        let variesLocally = localKey != dimensions.key || localValue != value || localRotary != dimensions.rotary
        let flags: [Bool]?
        if variesLocally {
            flags = try localGeometryPattern(metadata: metadata, key: key, blocks: blocks)
        } else {
            flags = nil
        }
        guard kv.perLayer != nil || flags != nil || value != dimensions.key else { return nil }
        // An array supplies the iteration bound. Without one the unequal scalar K/V declaration is still
        // refused, rather than allocating layerCount geometry records from a potentially enormous scalar.
        guard let count = kv.perLayer?.count ?? flags?.count else {
            throw EngineError.unsupportedArchitecture(
                feature: "unequal key/value head widths",
                detail: "independent scalar widths need a bounded layer declaration before geometry can be materialised"
            )
        }
        if let layer = kv.perLayer?.firstIndex(of: 0) {
            // Zero names an attention-free layer, but this importer cannot map those array entries to a
            // supported recurrent block. Refuse the missing mapping, not recurrence in general, and do not
            // invent a positive head count.
            throw EngineError.unsupportedArchitecture(
                feature: "attention-free layers",
                detail: "\(key("attention.head_count_kv")) is 0 at layer \(layer), which declares a block "
                    + "without attention; this importer does not map zero-KV array entries to supported recurrent blocks"
            )
        }
        var result: [AttentionLayerGeometry] = []
        result.reserveCapacity(count)
        for layer in 0 ..< count {
            let local = flags?[layer] == true
            result.append(
                try AttentionLayerGeometry(
                    headCount: heads, keyValueHeadCount: kv.perLayer?[layer] ?? kv.first,
                    keyDimension: local ? localKey : dimensions.key,
                    valueDimension: local ? localValue : value,
                    ropeDimension: local ? localRotary : dimensions.rotary))
        }
        return result
    }

    private static func localGeometryPattern(
        metadata: ModelMetadata, key: (String) -> String, blocks: (total: Int, trunk: Int)
    ) throws(EngineError) -> [Bool] {
        let name = key("attention.sliding_window_pattern")
        guard let entries = metadata[name]?.arrayValue else {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer attention geometry",
                detail: "local dimensions require an explicit per-layer \(name) array; no pattern is guessed")
        }
        guard entries.count == blocks.total else {
            throw EngineError.shapeMismatch(expected: [blocks.total], actual: [entries.count])
        }
        var flags: [Bool] = []
        flags.reserveCapacity(entries.count)
        for entry in entries {
            switch entry {
                case .boolean(let flag): flags.append(flag)
                case .integer(0), .unsignedInteger(0): flags.append(false)
                case .integer(1), .unsignedInteger(1): flags.append(true)
                default:
                    throw EngineError.metadataTypeMismatch(key: name, expected: "array of booleans or 0/1 integers")
            }
        }
        return Array(flags.prefix(blocks.trunk))
    }
}
