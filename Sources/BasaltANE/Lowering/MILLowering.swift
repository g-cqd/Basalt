import BasaltCore

import struct Foundation.Data

/// Turns a ``ComputeGraph`` into MIL text and a packed constant blob.
///
/// **This is the part of the backend worth having.** Everything downstream is a
/// handful of `objc_msgSend` calls; the value is in knowing which of a hundred
/// plausible spellings the compiler accepts, and that knowledge is only useful
/// if it is written down somewhere a test can check. So this type touches no
/// private API, allocates no device memory, and runs identically on a machine
/// with no accelerator at all — which is where its tests run.
///
/// The lowering is a single forward pass in three parts: classify every edge,
/// plan the constants so the blob can be packed before any offset is needed,
/// then emit. Nothing is revisited, so the emitted text is a deterministic
/// function of the graph and can be used as a compilation cache key.
public struct MILLowering {
    let graph: ComputeGraph
    var emitter = MILEmitter()

    /// Layout of every value that has one, by graph name.
    private var layouts: [String: ANETensorLayout] = [:]

    /// MIL identifier of each compiled-in constant, by graph name.
    private var constantIdentifiers: [String: String] = [:]

    /// Lowers a region.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` for
    ///   anything this hardware refuses, with the reason in the operation
    ///   string. One case for every refusal is deliberate:
    ///   ``GraphBackend/compile(_:)`` documents it as "split here", so a shape
    ///   or an op the accelerator will not take becomes a partition decision
    ///   rather than a failed model load.
    /// - Complexity: O(*nodes* · *operands* + *constant bytes*). One pass over
    ///   the graph and one copy of each constant.
    public static func lower(_ graph: ComputeGraph) throws(EngineError) -> MILProgram {
        try graph.validate()
        var lowering = MILLowering(graph: graph)
        return try lowering.run()
    }

    private init(graph: ComputeGraph) {
        self.graph = graph
    }

    // MARK: - The pass

    private mutating func run() throws(EngineError) -> MILProgram {
        try classifyBoundary()
        try classifyInterior()
        let planned = try planConstants()
        var packed: [(name: String, bytes: Data)] = []
        packed.reserveCapacity(planned.count)
        for constant in planned { packed.append((constant.name, constant.bytes)) }
        let blob = ANEWeightsBlob(constants: packed)
        try declareConstants(planned, blob: blob)
        for node in graph.nodes { try emit(node) }

        let signature = try procedureSignature()
        let returns = try emitReturns()
        // Sorted, not in declaration order: the compiler assigns surface indices
        // by ASCII byte order of the identifier, and the signature order it
        // reads back is decoration. See ``MILProgram/inputs``.
        var inputs: [MILBinding] = []
        for value in graph.inputs {
            inputs.append(
                MILBinding(
                    name: value.name, milIdentifier: emitter.symbols.identifier(for: value.name),
                    layout: try layout(of: value.name)))
        }
        var outputs: [MILBinding] = []
        for (value, identifier) in zip(graph.outputs, returns) {
            outputs.append(
                MILBinding(
                    name: value.name, milIdentifier: identifier,
                    layout: try layout(of: value.name)))
        }
        return MILProgram(
            text: emitter.program(signature: signature, returns: returns),
            weights: blob.bytes,
            inputs: inputs.sorted(by: MILBinding.precedes),
            outputs: outputs.sorted(by: MILBinding.precedes))
    }

    /// Checks the two rules that are absolute at a region's edge: fp16, and a
    /// rank the hardware survives.
    private mutating func classifyBoundary() throws(EngineError) {
        for value in graph.inputs + graph.outputs {
            guard value.dataType == ANEGraphConstraints.boundaryDataType else {
                throw refusal(
                    "\(value.name) is \(value.dataType.rawValue); a compiled region's inputs "
                        + "and outputs must be \(ANEGraphConstraints.boundaryDataType.rawValue) "
                        + "on build \(ANEGraphConstraints.verifiedBuild). The fp32-plus-cast "
                        + "signature in the published examples no longer compiles")
            }
            layouts[value.name] = try ANETensorLayout.classify(value.shape, of: value.name)
        }
    }

    /// Classifies every node output, and refuses any operation the compiler will
    /// not take before a single byte is emitted.
    private mutating func classifyInterior() throws(EngineError) {
        for node in graph.nodes {
            guard ANEGraphConstraints.supportedOperations.contains(node.operation) else {
                throw refusal(ANEGraphConstraints.unsupportedReason(for: node.operation))
            }
            guard node.output.dataType == ANEGraphConstraints.boundaryDataType else {
                throw refusal(
                    "\(node.output.name) is \(node.output.dataType.rawValue); every edge this "
                        + "lowering emits is \(ANEGraphConstraints.boundaryDataType.rawValue)")
            }
            layouts[node.output.name] = try ANETensorLayout.classify(
                node.output.shape, of: node.output.name)
        }
    }

    /// Works out the declared shape of every compiled-in constant, in the order
    /// they are first read.
    ///
    /// Done before any text is emitted because a `BLOBFILE` offset cannot be
    /// written until the blob has been packed, and the blob cannot be packed
    /// until every constant and its size is known.
    private func planConstants() throws(EngineError) -> [PlannedConstant] {
        var planned: [PlannedConstant] = []
        var seen: [String: [Int]] = [:]
        for node in graph.nodes {
            for entry in try constantDimensions(of: node) {
                if let existing = seen[entry.name] {
                    guard existing == entry.dimensions else {
                        throw refusal(
                            "constant \(entry.name) is read at "
                                + "\(ANETensorLayout.milShape(existing)) and at "
                                + "\(ANETensorLayout.milShape(entry.dimensions)); a constant is "
                                + "declared once and cannot be reshaped between uses")
                    }
                    continue
                }
                // A generated constant — the rotation a rope lowers to — is
                // packed once per geometry, so two rope nodes of the same head
                // width share it however many blocks apart they are.
                if let generated = entry.generated {
                    guard graph.constants[entry.name] == nil else {
                        throw refusal(
                            "constant \(entry.name) is supplied by the graph and is also the name "
                                + "this lowering generates a rotation under; rename it")
                    }
                    seen[entry.name] = entry.dimensions
                    planned.append(
                        PlannedConstant(
                            name: entry.name, dimensions: entry.dimensions, bytes: generated))
                    continue
                }
                guard let view = graph.constants[entry.name] else { continue }
                guard view.quantisation == .none(ANEGraphConstraints.constantDataType) else {
                    throw refusal(
                        "constant \(entry.name) is \(view.quantisation); the weights blob carries "
                            + "one dtype tag for the whole file and only "
                            + "\(ANEGraphConstraints.constantDataType.rawValue) compiles, so a "
                            + "packed weight must be dequantised before it reaches this backend")
                }
                guard entry.dimensions.reduce(1, *) == view.elementCount else {
                    throw refusal(
                        "constant \(entry.name) holds \(view.elementCount) elements but is read "
                            + "as \(ANETensorLayout.milShape(entry.dimensions))")
                }
                seen[entry.name] = entry.dimensions
                planned.append(
                    PlannedConstant(
                        name: entry.name, dimensions: entry.dimensions, bytes: view.bytes))
            }
        }
        return planned
    }

    /// Emits every `BLOBFILE` constant declaration up front.
    ///
    /// All of them before any operation, rather than interleaved at first use:
    /// SSA order is satisfied either way, and a block of declarations followed
    /// by a block of arithmetic is what a person reading the emitted text can
    /// check against the graph.
    private mutating func declareConstants(
        _ planned: [PlannedConstant], blob: ANEWeightsBlob
    ) throws(EngineError) {
        for constant in planned {
            guard let offset = blob.headerOffset(of: constant.name) else {
                throw refusal("constant \(constant.name) was planned but not packed")
            }
            let identifier = emitter.symbols.identifier(for: constant.name)
            constantIdentifiers[constant.name] = identifier
            emitter.blobConstant(
                identifier: identifier, dimensions: constant.dimensions, headerOffset: offset)
        }
    }

    /// The procedure signature, in graph input order — which is the order the
    /// runtime binds surfaces in.
    private mutating func procedureSignature() throws(EngineError) -> [String] {
        var declarations: [String] = []
        declarations.reserveCapacity(graph.inputs.count)
        for value in graph.inputs {
            let layout = try self.layout(of: value.name)
            declarations.append("\(layout.milType) \(emitter.symbols.identifier(for: value.name))")
        }
        return declarations
    }

    /// The returned identifiers.
    ///
    /// An output no node produces — a region that passes an input straight
    /// through — is given an `identity` first. Returning a livein directly was
    /// never verified, and the copy costs one elementwise pass inside a
    /// procedure that is already paying its dispatch.
    private mutating func emitReturns() throws(EngineError) -> [String] {
        let produced = Set(graph.nodes.map(\.output.name))
        var returns: [String] = []
        returns.reserveCapacity(graph.outputs.count)
        for value in graph.outputs {
            if produced.contains(value.name) {
                returns.append(emitter.symbols.identifier(for: value.name))
                continue
            }
            let layout = try self.layout(of: value.name)
            let source = emitter.symbols.identifier(for: value.name)
            let result = emitter.symbols.temporary("\(value.name)_out")
            emitter.operation(
                "identity", result: result, dimensions: layout.milDimensions,
                arguments: [("x", source)])
            returns.append(result)
        }
        return returns
    }

    // MARK: - Shared helpers used by the per-operation lowering

    /// The layout of a named value.
    func layout(of name: String) throws(EngineError) -> ANETensorLayout {
        guard let layout = layouts[name] else {
            throw refusal("\(name) has no classified layout")
        }
        return layout
    }

    /// The layout of a named value, or `nil` when the name is a compiled-in
    /// constant rather than a value in flight.
    ///
    /// The distinction is what tells a projection from a contraction: a `matmul`
    /// whose right operand has a layout is contracting two activations, and one
    /// whose right operand has none is reading a weight.
    ///
    /// - Complexity: O(1).
    func valueLayout(of name: String) -> ANETensorLayout? { layouts[name] }

    /// The MIL identifier of an operand, whether it is a value or a constant.
    mutating func operand(_ name: String) throws(EngineError) -> String {
        if let identifier = constantIdentifiers[name] { return identifier }
        guard layouts[name] != nil else {
            throw refusal("\(name) is neither a classified value nor a compiled-in constant")
        }
        return emitter.symbols.identifier(for: name)
    }

    /// The view behind a compiled-in constant, or `nil` for a runtime value.
    func constant(_ name: String) -> TensorView? { graph.constants[name] }

    /// The MIL axis index a node's `axis` attribute names.
    ///
    /// ``GraphAttributes/axis`` indexes ``TensorShape/dimensions``, innermost
    /// first, and a negative value counts back from the outermost — so `0` and
    /// `-1` both name the innermost axis and both map to the same MIL index.
    ///
    /// The default when no axis is given is **not** the innermost one. In
    /// `[1, C, 1, S]` the model width lives on the channel axis and the token
    /// index on the innermost axis, so a normalisation with no axis stated means
    /// the channels. Getting this wrong normalises across tokens, which produces
    /// plausible-looking output and a model that says nothing.
    ///
    /// - Complexity: O(1).
    static func milAxis(
        _ axis: Int?, layout: ANETensorLayout, of name: String
    ) throws(EngineError) -> Int {
        let rank = layout.milDimensions.count
        guard let axis else {
            if case .channelSequence = layout { return 1 }
            return rank - 1
        }
        let index = axis >= 0 ? rank - 1 - axis : rank + axis
        guard index >= 0, index < rank else {
            throw refusal("\(name): axis \(axis) is outside a rank-\(rank) shape")
        }
        return index
    }
}

/// A constant that will be packed, with the shape it will be declared at.
struct PlannedConstant {
    let name: String
    let dimensions: [Int]
    let bytes: Data
}

/// One constant an operation reads, and the shape that operation needs it
/// declared at.
struct ConstantUse {
    let name: String
    let dimensions: [Int]

    /// Bytes the lowering produces itself, for a constant no graph value
    /// supplies. `nil` means it comes from ``ComputeGraph/constants``.
    var generated: Data?
}
