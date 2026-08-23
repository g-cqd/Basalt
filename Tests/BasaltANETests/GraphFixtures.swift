import BasaltCore

import struct Foundation.Data

/// Builders for the graphs the lowering tests lower.
///
/// The one thing worth being careful about here is shape order. ``TensorShape``
/// stores extents innermost-first and MIL prints them outermost-first, so the
/// activation MIL spells `[1, C, 1, S]` is written `TensorShape([S, 1, C, 1])`.
/// Every fixture goes through ``channelSequence(channels:sequence:)`` so a test
/// that reads `[1, 64, 1, 32]` in an expected string can be trusted.
enum GraphFixtures {
    /// The transformer activation layout: MIL `[1, C, 1, S]`.
    static func channelSequence(channels: Int, sequence: Int) throws -> TensorShape {
        try TensorShape([sequence, 1, channels, 1])
    }

    /// MIL `[M, N]`.
    static func matrix(rows: Int, columns: Int) throws -> TensorShape {
        try TensorShape([columns, rows])
    }

    /// MIL `[1, C, S, 1]` — the rank that compiles and then fails at evaluate.
    static func trapLayout(channels: Int, sequence: Int) throws -> TensorShape {
        try TensorShape([1, sequence, channels, 1])
    }

    static func value(
        _ name: String, _ shape: TensorShape, type: TensorDataType = .float16
    ) -> GraphValue {
        GraphValue(name: name, shape: shape, dataType: type)
    }

    /// An fp16 constant of `elementCount` elements, filled with a repeating
    /// pattern so a packed blob has something distinguishable in it.
    static func constant(
        _ name: String, elementCount: Int, fill: UInt8 = 0x3C,
        quantisation: QuantisationScheme = .none(.float16)
    ) throws -> TensorView {
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([elementCount]), quantisation: quantisation,
            dataOffset: 0)
        return try TensorView(
            descriptor: descriptor,
            bytes: Data(repeating: fill, count: descriptor.byteCount))
    }

    /// A one-node graph over `[1, C, 1, S]`, which is what most spelling tests
    /// need.
    static func singleNode(
        _ operation: GraphOperation, inputs: [String] = ["x"],
        attributes: GraphAttributes = GraphAttributes(),
        constants: [String: TensorView] = [:],
        channels: Int = 64, sequence: Int = 32,
        outputChannels: Int? = nil
    ) throws -> ComputeGraph {
        let inputShape = try channelSequence(channels: channels, sequence: sequence)
        let outputShape = try channelSequence(
            channels: outputChannels ?? channels, sequence: sequence)
        return ComputeGraph(
            name: operation.rawValue,
            inputs: inputs.filter { constants[$0] == nil }.map { value($0, inputShape) },
            outputs: [value("y", outputShape)],
            constants: constants,
            nodes: [
                GraphNode(
                    operation: operation, inputs: inputs, output: value("y", outputShape),
                    attributes: attributes)
            ])
    }

    /// Everything between the procedure's `{` and its `}`, which is what a
    /// spelling test wants to assert on without restating the header.
    static func body(of text: String) -> [String] {
        text.split(separator: "\n").map(String.init)
            .filter { $0.hasPrefix("    ") }
            .map { String($0.dropFirst(4)) }
    }
}
