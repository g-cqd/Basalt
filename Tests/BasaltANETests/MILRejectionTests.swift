import BasaltCore
import Testing

@testable import BasaltANE

/// Every way this lowering refuses, and why refusing early matters.
///
/// The compiler these programs would otherwise go to answers with
/// `_ANECompiler : ANECCompile() FAILED` and nothing else — no line, no op, no
/// operand — and one of the cases below does not even fail there: `[1, C, S, 1]`
/// compiles cleanly and then fails at *evaluate*, which is inside a token, in
/// production, after the model has loaded.
///
/// So each refusal here is a compile the engine never has to run, and a
/// diagnostic that names the edge.
@Suite("MIL lowering refusals")
struct MILRejectionTests {
    /// Pulls the reason out of the one error case this package throws.
    private func reason(_ body: () throws -> some Any) -> String? {
        do {
            _ = try body()
            return nil
        } catch let error as EngineError {
            guard case .unsupportedOperation(let backend, let operation) = error else { return nil }
            #expect(backend == "ane.compiled")
            return operation
        } catch {
            return nil
        }
    }

    // MARK: - Data types

    @Test(arguments: [
        TensorDataType.float32, .bfloat16, .int32, .int8, .uint8
    ])
    func `a livein that is not fp16 is refused`(type: TensorDataType) throws {
        let shape = try GraphFixtures.channelSequence(channels: 8, sequence: 4)
        let graph = ComputeGraph(
            name: "typed",
            inputs: [GraphFixtures.value("x", shape, type: type)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .identity, inputs: ["x"], output: GraphFixtures.value("y", shape))
            ])
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("must be f16") == true)
        // The fp32-in / cast-to-fp16 signature every published example uses is
        // exactly what this rejects, so the message says so.
        #expect(detail?.contains("no longer compiles") == true)
    }

    @Test func `an interior edge that is not fp16 is refused`() throws {
        let shape = try GraphFixtures.channelSequence(channels: 8, sequence: 4)
        let graph = ComputeGraph(
            name: "typed", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .relu, inputs: ["x"],
                    output: GraphFixtures.value("h", shape, type: .float32)),
                GraphNode(
                    operation: .relu, inputs: ["h"], output: GraphFixtures.value("y", shape))
            ])
        #expect(reason { try MILLowering.lower(graph) }?.contains("every edge") == true)
    }

    // MARK: - Shapes

    @Test func `the rank that compiles and then fails at evaluate is refused here`() throws {
        // [1, C, S, 1]. A backend that validated by compiling would ship this
        // and meet it for the first time inside a token.
        let shape = try GraphFixtures.trapLayout(channels: 64, sequence: 32)
        let graph = ComputeGraph(
            name: "trap", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .identity, inputs: ["x"], output: GraphFixtures.value("y", shape))
            ])
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("[1, 64, 32, 1]") == true)
        #expect(detail?.contains("compiles and then fails at evaluate") == true)
        #expect(detail?.contains("use [1, C, 1, S]") == true)
    }

    @Test(arguments: [1, 5, 6])
    func `a rank outside the accepted set is refused`(rank: Int) throws {
        guard rank != 1 else { return }
        let shape = try TensorShape(Array(repeating: 2, count: rank))
        let graph = ComputeGraph(
            name: "rank", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .identity, inputs: ["x"], output: GraphFixtures.value("y", shape))
            ])
        #expect(reason { try MILLowering.lower(graph) }?.contains("outside the accepted set") == true)
    }

    @Test func `a rank-4 shape without a leading one is refused`() throws {
        let shape = try TensorShape([4, 1, 8, 2])
        let graph = ComputeGraph(
            name: "batched", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .identity, inputs: ["x"], output: GraphFixtures.value("y", shape))
            ])
        #expect(reason { try MILLowering.lower(graph) }?.contains("leading 1") == true)
    }

    // MARK: - Operations

    @Test func `a rotary embedding without its tables is refused`() throws {
        // The node takes the activation and the cos and sin tables. Given one
        // operand it is not a rope that needs splitting out, it is a caller who
        // has not said what rotation to apply.
        let graph = try GraphFixtures.singleNode(.rope)
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("three operands") == true)
        #expect(detail?.contains("Positions are values here") == true)
    }

    @Test func `a rotary embedding with no pairing is refused rather than guessed`() throws {
        // The one refusal in this file that prevents *plausible* output: both
        // pairings have identical shapes, and picking the wrong one gives text
        // that reads well and ignores word order.
        let graph = try GraphFixtures.singleNode(
            .rope, inputs: ["x", "rcos", "rsin"],
            attributes: GraphAttributes(headDimension: 32))
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("no pairing") == true)
        #expect(detail?.contains("ignores word order") == true)
    }

    @Test func `a rotary embedding with no head width is refused`() throws {
        let graph = try GraphFixtures.singleNode(
            .rope, inputs: ["x", "rcos", "rsin"],
            attributes: GraphAttributes(pairing: .halved))
        #expect(reason { try MILLowering.lower(graph) }?.contains("no headDimension") == true)
    }

    @Test(arguments: [7, 31, 48])
    func `a head width that does not tile the channels is refused`(width: Int) throws {
        // 64 channels: 7 and 31 are odd or do not divide, 48 divides nothing.
        // A grouped convolution needs whole heads and would otherwise be a
        // silently wrong grouping.
        let graph = try GraphFixtures.singleNode(
            .rope, inputs: ["x", "rcos", "rsin"],
            attributes: GraphAttributes(pairing: .halved, headDimension: width),
            channels: 64)
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("rope") == true)
        #expect(detail?.contains("even") == true || detail?.contains("whole number") == true)
    }

    @Test func `a rotary table that is not the activation's shape is refused`() throws {
        // A table with one value per channel would be a rotation that does not
        // depend on position, which is not a rope at all.
        let wide = try GraphFixtures.channelSequence(channels: 64, sequence: 32)
        let narrow = try GraphFixtures.channelSequence(channels: 64, sequence: 1)
        let graph = ComputeGraph(
            name: "rope",
            inputs: [
                GraphFixtures.value("x", wide), GraphFixtures.value("rcos", narrow),
                GraphFixtures.value("rsin", wide)
            ],
            outputs: [GraphFixtures.value("y", wide)],
            nodes: [
                GraphNode(
                    operation: .rope, inputs: ["x", "rcos", "rsin"],
                    output: GraphFixtures.value("y", wide),
                    attributes: GraphAttributes(pairing: .halved, headDimension: 32))
            ])
        #expect(reason { try MILLowering.lower(graph) }?.contains("must match the activation") == true)
    }

    @Test func `every operation this lowering spells is in the supported set`() throws {
        // The two sets are maintained separately — one is what the compiler
        // takes, the other is what this lowering emits — so they are compared
        // rather than derived from each other. Since rope gained a spelling the
        // only thing left outside is the node that owns a key/value cache, and
        // what excludes it is residency rather than any missing MIL op.
        for operation in GraphOperation.allCases where !ANEGraphConstraints.stateful.contains(operation) {
            #expect(
                ANEGraphConstraints.supportedOperations.contains(operation),
                "\(operation.rawValue) has a spelling but is not declared supported")
        }
        #expect(!ANEGraphConstraints.supportedOperations.contains(.attention))
        #expect(
            ANEGraphConstraints.unsupportedReason(for: .attention).contains("resident"),
            "a refusal has to say why, so a reader knows whether it is permanent")
    }

    @Test func `an operation given the wrong number of operands is refused`() throws {
        let graph = try GraphFixtures.singleNode(.add, inputs: ["x"])
        #expect(reason { try MILLowering.lower(graph) }?.contains("two operands") == true)
    }

    // MARK: - Constants

    @Test func `a quantised constant is refused, with the reason it cannot be packed`() throws {
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: [
                "w": try GraphFixtures.constant(
                    "w", elementCount: 64 * 64, quantisation: .q4_K)
            ])
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("one dtype tag for the whole file") == true)
        #expect(detail?.contains("dequantised") == true)
    }

    @Test func `a constant that cannot broadcast is refused, naming the shape that works`() throws {
        let graph = try GraphFixtures.singleNode(
            .multiply, inputs: ["x", "g"],
            constants: ["g": try GraphFixtures.constant("g", elementCount: 7)])
        let detail = reason { try MILLowering.lower(graph) }
        #expect(detail?.contains("cannot broadcast") == true)
        // The shape that does work is not the one the rank suggests.
        #expect(detail?.contains("[1, C, 1, 1]") == true)
        #expect(detail?.contains("[C] and [1, C] are rejected") == true)
    }

    @Test func `a constant of the wrong size for a projection is refused`() throws {
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: ["w": try GraphFixtures.constant("w", elementCount: 63)],
            channels: 64, outputChannels: 64)
        #expect(reason { try MILLowering.lower(graph) }?.contains("elements but is read as") == true)
    }

    // MARK: - Projections

    @Test func `a projection that changes the sequence length is refused`() throws {
        let input = try GraphFixtures.channelSequence(channels: 64, sequence: 32)
        let output = try GraphFixtures.channelSequence(channels: 64, sequence: 16)
        let graph = ComputeGraph(
            name: "bad", inputs: [GraphFixtures.value("x", input)],
            outputs: [GraphFixtures.value("y", output)],
            constants: ["w": try GraphFixtures.constant("w", elementCount: 64 * 64)],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphFixtures.value("y", output))
            ])
        #expect(reason { try MILLowering.lower(graph) }?.contains("keeps the sequence length") == true)
    }

    @Test func `a rank-3 matmul is refused as unverified rather than guessed at`() throws {
        let shape = try TensorShape([8, 4, 1])
        let graph = ComputeGraph(
            name: "batched", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            constants: ["w": try GraphFixtures.constant("w", elementCount: 64)],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphFixtures.value("y", shape))
            ])
        #expect(reason { try MILLowering.lower(graph) }?.contains("unverified") == true)
    }

    // MARK: - Numeric literals

    @Test func `an epsilon too small for the verified spelling is refused, not rounded`() throws {
        // Rounded to zero it would be a division by zero that nothing in the
        // emitted text shows, so it is refused instead. Exponent notation was
        // never verified against this compiler.
        let graph = try GraphFixtures.singleNode(
            .rmsNorm, attributes: GraphAttributes(epsilon: 1e-12))
        #expect(reason { try MILLowering.lower(graph) }?.contains("fixed-point") == true)
    }

    @Test func `a float literal never uses the locale's decimal separator`() throws {
        // `String(format: "%.9f")` goes through the C locale, and on a machine
        // set to a decimal comma it would emit `0,00001` — a MIL parse error
        // that only reproduces in one country.
        #expect(MILEmitter.fixedPoint(0.00001) == "0.00001")
        #expect(MILEmitter.fixedPoint(1) == "1.0")
        #expect(MILEmitter.fixedPoint(-0.125) == "-0.125")
        #expect(MILEmitter.fixedPoint(1e-12) == nil)
    }

    // MARK: - Structure

    @Test func `a graph that reads an undefined value is refused before lowering`() throws {
        let shape = try GraphFixtures.channelSequence(channels: 8, sequence: 4)
        let graph = ComputeGraph(
            name: "broken", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .add, inputs: ["x", "missing"],
                    output: GraphFixtures.value("y", shape))
            ])
        #expect(throws: EngineError.self) { try MILLowering.lower(graph) }
    }
}
