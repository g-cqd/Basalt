public import BasaltCore

import struct Foundation.Data

public struct MILLowering {
    let graph: ComputeGraph
    var emitter = MILEmitter()

    private var layouts: [String: ANETensorLayout] = [:]

    private var constantIdentifiers: [String: String] = [:]

    public static func lower(_ graph: ComputeGraph) throws(EngineError) -> MILProgram {
        try graph.validate()
        var lowering = MILLowering(graph: graph)
        return try lowering.run()
    }

    private init(graph: ComputeGraph) {
        self.graph = graph
    }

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
        // Sorted by ASCII byte order of the identifier — the compiler assigns surface indices that way, not by declaration order.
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

    private mutating func procedureSignature() throws(EngineError) -> [String] {
        var declarations: [String] = []
        declarations.reserveCapacity(graph.inputs.count)
        for value in graph.inputs {
            let layout = try self.layout(of: value.name)
            declarations.append("\(layout.milType) \(emitter.symbols.identifier(for: value.name))")
        }
        return declarations
    }

    /// An output no node produces is copied through `identity` first — returning a livein directly was never verified to work.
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

    func layout(of name: String) throws(EngineError) -> ANETensorLayout {
        guard let layout = layouts[name] else {
            throw refusal("\(name) has no classified layout")
        }
        return layout
    }

    /// `nil` when `name` names a compiled-in constant rather than a value in flight.
    func valueLayout(of name: String) -> ANETensorLayout? { layouts[name] }

    mutating func operand(_ name: String) throws(EngineError) -> String {
        if let identifier = constantIdentifiers[name] { return identifier }
        guard layouts[name] != nil else {
            throw refusal("\(name) is neither a classified value nor a compiled-in constant")
        }
        return emitter.symbols.identifier(for: name)
    }

    func constant(_ name: String) -> TensorView? { graph.constants[name] }

    /// No axis given means the channel axis, not the innermost one — getting this wrong silently normalises across tokens instead.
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

struct PlannedConstant {
    let name: String
    let dimensions: [Int]
    let bytes: Data
}

struct ConstantUse {
    let name: String
    let dimensions: [Int]

    var generated: Data?
}
