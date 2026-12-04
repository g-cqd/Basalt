/// Describes the distinct rotary table inputs a compiled `DecodeGraph` needs.
/// Standard checkpoints use one table pair (`[queryCos, querySin, keyCos, keySin]`); checkpoints with per-layer
/// rotary bases or heterogeneous head dimensions (Gemma 3, Gemma 4) allocate one table set per unique
/// `(headCount, keyValueHeadCount, headDimension, rotaryDimension, base)` signature.
public struct RotaryTableSpec: Sendable, Hashable {
    public let id: String
    public let queryHeads: Int
    public let keyValueHeads: Int
    public let headDimension: Int
    public let rotaryDimension: Int
    public let inverseFrequencies: [Float]

    public var queryCosineName: String { id.isEmpty ? "rope.cos.query" : "rope.\(id).cos.query" }
    public var querySineName: String { id.isEmpty ? "rope.sin.query" : "rope.\(id).sin.query" }
    public var keyCosineName: String { id.isEmpty ? "rope.cos.key" : "rope.\(id).cos.key" }
    public var keySineName: String { id.isEmpty ? "rope.sin.key" : "rope.\(id).sin.key" }

    var tables: DecodeGraphBuilder.RotaryTables {
        DecodeGraphBuilder.RotaryTables(
            queryCosine: queryCosineName, querySine: querySineName,
            keyCosine: keyCosineName, keySine: keySineName)
    }

    public var queryWidth: Int { queryHeads * headDimension }
    public var keyWidth: Int { keyValueHeads * headDimension }

    /// Resolves the ordered list of rotary table specs and per-layer index mapping for a model.
    public static func resolve(
        architecture: ArchitectureMetadata, support: ArchitectureSupport, layerCount: Int
    ) throws(EngineError) -> (specs: [Self], layerSpecIndex: [Int]) {
        struct Key: Hashable {
            let qHeads: Int
            let kvHeads: Int
            let headDim: Int
            let rotDim: Int
            let freqs: [UInt32]
        }
        var specs: [Self] = []
        var byKey: [Key: Int] = [:]
        var layerMap = [Int](repeating: 0, count: layerCount)
        for layer in 0 ..< layerCount {
            if architecture.isLinearAttention(layer: layer) { continue }
            let geom = try architecture.attentionGeometry(atLayer: layer)
            let qHeads = geom?.headCount ?? architecture.headCount
            let kvHeads = geom?.keyValueHeadCount ?? architecture.keyValueHeadCount
            let headDim = geom?.keyDimension ?? architecture.headDimension
            let rotDim = geom?.ropeDimension ?? architecture.ropeDimension
            let base = support.rotary.base(ofLayer: layer)
            let freqs: [Float]
            if rotDim != architecture.ropeDimension {
                freqs = support.scaling.inverseFrequencies(headDimension: rotDim, theta: base)
            } else {
                freqs = support.rotary.table(ofLayer: layer)
            }
            let key = Key(
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, rotDim: rotDim,
                freqs: freqs.map(\.bitPattern))
            if let existing = byKey[key] {
                layerMap[layer] = existing
            } else {
                let idx = specs.count
                let id = idx == 0 ? "" : "g\(idx)"
                specs.append(
                    Self(
                        id: id, queryHeads: qHeads, keyValueHeads: kvHeads,
                        headDimension: headDim, rotaryDimension: rotDim,
                        inverseFrequencies: freqs))
                byKey[key] = idx
                layerMap[layer] = idx
            }
        }
        if specs.isEmpty {
            specs.append(
                Self(
                    id: "", queryHeads: architecture.headCount,
                    keyValueHeads: architecture.keyValueHeadCount,
                    headDimension: architecture.headDimension,
                    rotaryDimension: architecture.ropeDimension,
                    inverseFrequencies: support.inverseFrequencies))
        }
        return (specs, layerMap)
    }
}
