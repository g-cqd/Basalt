import BasaltCore

/// Validates file-supplied scalar dimensions before division, projection planning or narrowing to fp32.
enum MLXConfigurationValidation {
    static func positive(_ value: Int, field: String) throws(EngineError) -> Int {
        guard value > 0 else {
            throw EngineError.malformedField("config.json: \(field) must be positive, found \(value)")
        }
        return value
    }

    static func product(_ lhs: Int, _ rhs: Int, field: String) throws(EngineError) -> Int {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw EngineError.malformedField("config.json: \(field) overflows (\(lhs) * \(rhs))")
        }
        return value
    }

    static func feedForward(_ declared: Int?, embedding: Int) throws(EngineError) -> Int {
        if let declared { return try positive(declared, field: "intermediate_size") }
        return try product(4, embedding, field: "intermediate_size default")
    }

    static func keyValueHeads(_ declared: Int?, heads: Int) throws(EngineError) -> Int {
        let value = try positive(declared ?? heads, field: "num_key_value_heads")
        guard heads % value == 0 else {
            throw EngineError.malformedField("config.json: num_key_value_heads must divide num_attention_heads")
        }
        return value
    }

    static func headDimension(_ declared: Int?, embedding: Int, heads: Int) throws(EngineError) -> Int {
        if let declared { return try positive(declared, field: "head_dim") }
        guard embedding % heads == 0 else {
            throw EngineError.malformedField(
                "config.json: head_dim is absent but hidden_size is not divisible by num_attention_heads")
        }
        return try positive(embedding / heads, field: "head_dim")
    }

    static func vocabulary(_ declared: Int?) throws(EngineError) -> Int {
        // The legacy absent-field sentinel is retained; it is not an explicit declaration of zero tokens.
        guard let declared else { return 0 }
        return try positive(declared, field: "vocab_size")
    }

    static func positiveFloat(_ value: Double, field: String) throws(EngineError) -> Float {
        let narrowed = Float(value)
        guard value.isFinite, value > 0, narrowed.isFinite, narrowed > 0 else {
            throw EngineError.malformedField(
                "config.json: \(field) must remain positive and finite in fp32, found \(value)")
        }
        return narrowed
    }
}
