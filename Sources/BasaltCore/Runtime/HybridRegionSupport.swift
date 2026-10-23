/// What the speculative regions share: compiling a graph whole, and staging a few positions' rotation tables.
enum HybridRegions {
    /// `graph` compiled by whichever backend takes the whole of it and will drive `cache`, or the reason none did.
    static func compileWhole(
        _ graph: ComputeGraph, model: LanguageModel, over cache: any KeyValueCache, named what: String
    ) async -> (compiled: (any CompiledGraph)?, declined: String?) {
        let plan = model.dispatcher.plan(graph)
        guard plan.fallbackNodes.isEmpty, plan.regions.count == 1, let region = plan.regions.first,
            region.nodes.count == graph.nodes.count,
            let compiler = model.dispatcher.backends.lazy
                .compactMap({ $0 as? any GraphBackend })
                .first(where: { $0.identifier == region.backend })
        else {
            return (nil, "no backend takes the whole \(what)")
        }
        do {
            let compiled = try await compiler.compile(graph)
            guard compiled.accepts(cache) else {
                return (nil, "\(region.backend) compiled the \(what) and will not drive this cache")
            }
            return (compiled, nil)
        } catch {
            return (nil, "\(region.backend) refused the \(what): \(error)")
        }
    }
}

extension CompiledGraph {
    /// Runs the region and hands back the outputs named, in order; refused, naming it, when one is missing.
    func outputs(
        _ names: [String], of inputs: [String: TensorView], into storage: inout [String: MutableTensor],
        cache: any KeyValueCache
    ) throws(EngineError) -> [MutableTensor] {
        try execute(inputs: inputs, outputs: &storage, cache: cache)
        var found: [MutableTensor] = []
        for name in names {
            guard let tensor = storage[name] else { throw EngineError.missingTensor(name: name) }
            found.append(tensor)
        }
        return found
    }
}

/// The four rotation tables a region reads, for `tokens` positions, refilled per call.
struct RotaryStaging: ~Copyable {
    var queryCosine: MutableTensor
    var querySine: MutableTensor
    var keyCosine: MutableTensor
    var keySine: MutableTensor

    init(_ architecture: ArchitectureMetadata, tokens: Int) throws(EngineError) {
        let query = try TensorShape([architecture.headCount * architecture.headDimension, tokens])
        let key = try TensorShape([architecture.keyValueHeadCount * architecture.headDimension, tokens])
        queryCosine = MutableTensor(dataType: .float32, shape: query)
        querySine = MutableTensor(dataType: .float32, shape: query)
        keyCosine = MutableTensor(dataType: .float32, shape: key)
        keySine = MutableTensor(dataType: .float32, shape: key)
    }

    /// Fills the tables for `positions` and returns them under the names a region declares, beside `inputs`.
    mutating func inputs(
        at positions: [Int], model: LanguageModel, adding inputs: [String: TensorView]
    ) throws(EngineError) -> [String: TensorView] {
        let architecture = model.architecture
        let schedule = DecodeGraphBuilder.RotaryTables.Schedule(
            headDimension: architecture.headDimension, pairing: architecture.ropePairing,
            inverseFrequencies: model.support.inverseFrequencies)
        DecodeGraphBuilder.RotaryTables.fill(
            cosine: &queryCosine, sine: &querySine, positions: positions, heads: architecture.headCount,
            schedule: schedule)
        DecodeGraphBuilder.RotaryTables.fill(
            cosine: &keyCosine, sine: &keySine, positions: positions, heads: architecture.keyValueHeadCount,
            schedule: schedule)
        let names = DecodeGraphBuilder.RotaryTables.standard
        var all = inputs
        all[names.queryCosine] = try queryCosine.view(named: names.queryCosine)
        all[names.querySine] = try querySine.view(named: names.querySine)
        all[names.keyCosine] = try keyCosine.view(named: names.keyCosine)
        all[names.keySine] = try keySine.view(named: names.keySine)
        return all
    }
}
