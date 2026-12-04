import BasaltCore

/// A GGUF integer declaration, either scalar or one entry per stored block. Only declared draft
/// blocks are stripped; an array never becomes the fallback merely because it is not a scalar.
struct GGUFIntegerField {
    let first: Int
    let perLayer: [Int]?

    init(scalar: Int) {
        self.first = scalar
        self.perLayer = nil
    }

    init(value: MetadataValue, key: String, blocks: (total: Int, trunk: Int)) throws(EngineError) {
        if case .array(let entries) = value {
            guard blocks.trunk >= 0, blocks.trunk <= blocks.total else {
                throw EngineError.invalidShape(dimensions: [blocks.total, blocks.trunk])
            }
            guard entries.count == blocks.total else {
                throw EngineError.shapeMismatch(expected: [blocks.total], actual: [entries.count])
            }
            var decoded: [Int] = []
            decoded.reserveCapacity(entries.count)
            for entry in entries { decoded.append(try Self.integer(entry, key: key)) }
            guard blocks.trunk > 0 else {
                throw EngineError.malformedField("\(key) has no trunk entries")
            }
            self.first = decoded[0]
            self.perLayer = Array(decoded.prefix(blocks.trunk))
        } else {
            self.first = try Self.integer(value, key: key)
            self.perLayer = nil
        }
    }

    static func read(
        _ metadata: ModelMetadata, key: String, fallback: Int, blocks: (total: Int, trunk: Int)
    ) throws(EngineError) -> Self {
        guard let value = metadata[key] else { return Self(scalar: fallback) }
        return try Self(value: value, key: key, blocks: blocks)
    }

    static func integer(_ value: MetadataValue, key: String) throws(EngineError) -> Int {
        switch value {
            case .integer, .unsignedInteger:
                guard let integer = value.intValue else {
                    throw EngineError.metadataTypeMismatch(key: key, expected: "integer fitting Int")
                }
                return integer
            default:
                throw EngineError.metadataTypeMismatch(key: key, expected: "integer")
        }
    }

    static func scalar(_ metadata: ModelMetadata, key: String, fallback: Int) throws(EngineError) -> Int {
        guard let value = metadata[key] else { return fallback }
        return try integer(value, key: key)
    }

    static func feedForward(
        _ metadata: ModelMetadata, key: String, embedding: Int, blocks: (total: Int, trunk: Int),
        allowPerLayer: Bool = false
    ) throws(EngineError) -> (first: Int, perLayer: [Int]?) {
        if let value = metadata[key] {
            let field = try Self(value: value, key: key, blocks: blocks)
            if allowPerLayer {
                guard field.first >= 0, field.perLayer?.allSatisfy({ $0 >= 0 }) != false else {
                    throw EngineError.invalidShape(dimensions: field.perLayer ?? [field.first])
                }
                let varies = field.perLayer?.allSatisfy({ $0 == field.first }) == false
                return (field.first, varies ? field.perLayer : nil)
            }
            return (try field.uniformValue(key: key), nil)
        }
        let (fallback, overflow) = embedding.multipliedReportingOverflow(by: 4)
        guard !overflow else { throw EngineError.malformedField("\(key) default overflows Int") }
        return (fallback, nil)
    }

    private func uniformValue(key: String) throws(EngineError) -> Int {
        guard first >= 0 else { throw EngineError.invalidShape(dimensions: [first]) }
        guard perLayer?.allSatisfy({ $0 == first }) != false else {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer feed-forward widths",
                detail: "\(key) declares different trunk widths; replacing them by a scalar is not execution support")
        }
        return first
    }
}
