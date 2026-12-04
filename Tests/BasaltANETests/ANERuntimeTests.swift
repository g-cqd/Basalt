import BasaltCore
import Testing

import struct Foundation.Data

@testable import BasaltANE

/// The bridge to the private framework, and the gate in front of it.
///
/// Every test that needs the hardware is conditioned on ``ANERuntime/isAvailable``
/// so this suite passes on a machine where the framework is absent, the classes
/// have been renamed, or the neural engine is fused off. That is the whole point
/// of the probe: a package that cannot run this backend still builds and still
/// tests, and reports why rather than trapping.
@Suite("ANE runtime")
struct ANERuntimeTests {
    @Test func `the probe answers, and says why when the answer is no`() {
        // Never skipped. On hardware that has the accelerator this asserts it
        // was found; on hardware that does not, it asserts the refusal carries
        // a reason someone can act on.
        switch ANERuntime.availability {
            case .available:
                #expect(ANERuntime.isAvailable)
            case .frameworkUnavailable(let detail), .interfaceChanged(let detail),
                .deviceAbsent(let detail):
                #expect(!detail.isEmpty, "an unavailable backend must say what it checked")
                #expect(!ANERuntime.isAvailable)
        }
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `Abysm runtime contract verifies all private ANE bridge selectors and signatures`() {
        let report = ANERuntimeContract.audit()
        #expect(report.coreBridgeValid, "core bridge drift: \(report.failures)")
        #expect(report.directEvaluateValid, "direct evaluate drift: \(report.failures)")
        #expect(report.sharedEventsValid, "shared events drift: \(report.failures)")
        #expect(report.failures.isEmpty, "unexpected failures: \(report.failures)")
    }

    @Test func `the probe is stable across calls`() {
        // It caches four class pointers behind a pthread_once, and a second
        // caller seeing a half-initialised result would message nil and get a
        // silent zero.
        #expect(ANERuntime.availability == ANERuntime.availability)
    }

    @Test func `a build mismatch is reported rather than refused`() {
        // The constraints are what one compiler accepted on one build. Refusing
        // to run on the next one would be worse than trying: a compile failure
        // is early, clean and legible, and a silent refusal is neither.
        if ANERuntime.osBuild == ANEGraphConstraints.verifiedBuild {
            #expect(ANERuntime.buildWarning == nil)
        } else {
            #expect(ANERuntime.buildWarning?.contains(ANEGraphConstraints.verifiedBuild) == true)
        }
    }

    // MARK: - End to end, on hardware

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `an emitted identity region compiles, loads and returns what it was given`() throws {
        // Real fp16 values, not arbitrary bit patterns: an identity through the
        // hardware is free to return a different NaN encoding or flush a
        // denormal, and a byte-for-byte comparison of random patterns would be
        // testing that rather than the round trip.
        let program = try MILLowering.lower(
            try GraphFixtures.singleNode(.identity, channels: 64, sequence: 32))
        let model = try ANEModel(program: program)
        let values = (0 ..< (64 * 32)).map { Float16($0 % 23) / 4 - 2 }
        try model.write(Self.bytes(of: values), toInput: 0)
        try model.evaluate()
        var output = MutableTensor(
            dataType: .float16, shape: try GraphFixtures.channelSequence(channels: 64, sequence: 32))
        try model.read(output: 0, into: &output)
        #expect(try output.toFloat32Array() == values.map(Float.init))
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [1, 2, 7, 8, 16, 31, 32, 33, 48, 64])
    func `a region survives an innermost extent that is not a multiple of 32`(
        sequence: Int
    ) throws {
        // The constraint that would have shipped. The hardware pads every row to
        // 64 bytes; a surface sized to the dense tensor fails at evaluate, and a
        // surface merely large enough succeeds and returns rows read at the
        // wrong stride. Every earlier measurement used a multiple of 32, where
        // the two layouts coincide — and a decode step is one token wide, which
        // is exactly where they do not.
        let program = try MILLowering.lower(
            try GraphFixtures.singleNode(.relu, channels: 16, sequence: sequence))
        let model = try ANEModel(program: program)
        let values = (0 ..< (16 * sequence)).map { Float16($0 % 11) - 5 }
        try model.write(Self.bytes(of: values), toInput: 0)
        try model.evaluate()
        var output = MutableTensor(
            dataType: .float16,
            shape: try GraphFixtures.channelSequence(channels: 16, sequence: sequence))
        try model.read(output: 0, into: &output)
        #expect(try output.toFloat32Array() == values.map { Float(Swift.max($0, 0)) })
    }

    @Test func `the padded surface is larger than the tensor exactly when it must be`() {
        // Pure arithmetic, so it runs everywhere.
        let decode = ANETensorLayout.channelSequence(channels: 4096, sequence: 1)
        #expect(decode.rowByteCount == 2)
        #expect(decode.rowStrideByteCount == 64)
        #expect(decode.surfaceByteCount == 4096 * 64)
        #expect(!decode.isDenselyPacked)

        let prefill = ANETensorLayout.channelSequence(channels: 4096, sequence: 32)
        #expect(prefill.rowStrideByteCount == 64)
        #expect(prefill.surfaceByteCount == prefill.elementCount * 2)
        #expect(prefill.isDenselyPacked)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `relu on the hardware agrees with relu on the host`() throws {
        // The smallest end-to-end numerical check there is: it proves the
        // emitted signature, the surface binding and the output ordering are
        // all right at once, without a matmul's tolerance argument.
        let program = try MILLowering.lower(
            try GraphFixtures.singleNode(.relu, channels: 16, sequence: 8))
        let model = try ANEModel(program: program)
        let values = (0 ..< (16 * 8)).map { Float16($0 % 7) - 3 }
        try model.write(Self.bytes(of: values), toInput: 0)
        try model.evaluate()
        var output = MutableTensor(
            dataType: .float16, shape: try GraphFixtures.channelSequence(channels: 16, sequence: 8))
        try model.read(output: 0, into: &output)
        #expect(try output.toFloat32Array() == values.map { Float(Swift.max($0, 0)) })
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a whole fused block compiles as one procedure`() throws {
        // Seven nodes, three weight-bearing projections, one dispatch. The
        // measurement this backend exists for is that this compiles at all.
        let program = try MILLowering.lower(try TransformerBlockFixture.graph())
        let model = try ANEModel(program: program)
        try model.write(Data(count: program.inputs[0].byteCount), toInput: 0)
        try model.evaluate()
        #expect(model.outputs.map(\.byteCount) == [64 * 32 * 2])
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a multi-output region binds surfaces by name, not by return order`() throws {
        // The constraint that silently corrupts an attention block. The compiler
        // assigns surface indices in ASCII byte order of the identifier, so a
        // procedure returning `(sum, difference)` hands back `difference` on
        // surface 0. Measured directly: `main(zulu, alpha)` computing
        // `zulu - alpha` with 5 on surface 0 and 2 on surface 1 returns -3.
        //
        // A one-in one-out region — which is every published example — cannot
        // show this.
        let shape = try GraphFixtures.channelSequence(channels: 16, sequence: 8)
        let graph = ComputeGraph(
            name: "twoWay",
            inputs: [GraphFixtures.value("a", shape), GraphFixtures.value("b", shape)],
            outputs: [GraphFixtures.value("sum", shape), GraphFixtures.value("difference", shape)],
            nodes: [
                GraphNode(
                    operation: .add, inputs: ["a", "b"],
                    output: GraphFixtures.value("sum", shape)),
                GraphNode(
                    operation: .subtract, inputs: ["a", "b"],
                    output: GraphFixtures.value("difference", shape))
            ])
        let program = try MILLowering.lower(graph)
        // Declared `(sum, difference)`, bound `difference` first.
        #expect(program.outputs.map(\.name) == ["difference", "sum"])
        #expect(program.text.contains("-> (sum, difference)"))

        let model = try ANEModel(program: program)
        let first = [Float16](repeating: 5, count: 16 * 8)
        let second = [Float16](repeating: 2, count: 16 * 8)
        // Indices come from the program, which is a plain value; `#require`
        // cannot borrow the noncopyable model inside a macro expansion.
        let sumIndex = program.outputs.firstIndex { $0.name == "sum" } ?? -1
        let differenceIndex = program.outputs.firstIndex { $0.name == "difference" } ?? -1
        try model.write(
            Self.bytes(of: first),
            toInput: program.inputs.firstIndex { $0.name == "a" } ?? -1)
        try model.write(
            Self.bytes(of: second),
            toInput: program.inputs.firstIndex { $0.name == "b" } ?? -1)
        try model.evaluate()
        var sum = MutableTensor(dataType: .float16, shape: shape)
        var difference = MutableTensor(dataType: .float16, shape: shape)
        try model.read(output: sumIndex, into: &sum)
        try model.read(output: differenceIndex, into: &difference)
        #expect(try sum.toFloat32Array().allSatisfy { $0 == 7 })
        #expect(try difference.toFloat32Array().allSatisfy { $0 == 3 })
    }

    @Test func `bindings are ordered by the bytes of the mangled identifier`() throws {
        // Pure arithmetic, so it runs on a machine with no accelerator. The
        // order was established by feeding the compiler four names chosen so
        // that byte order and case-insensitive order disagree.
        let projections = try MILLowering.lower(try TransformerBlockFixture.attentionProjections())
        #expect(projections.outputs.map(\.name) == ["k", "q", "v"])
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a program the compiler rejects fails with the phase and the reason`() throws {
        // Hand-written rather than lowered, because the lowering refuses this
        // program before it can be emitted — which is the point of the lowering.
        // An operation no compiler defines, rather than an fp32 edge: the fp32
        // identity this test used to send is rejected on 26A5388g and compiles on
        // 26B5112a, so it measured the OS, not the error path.
        let broken = MILProgram(
            text: """
                program(1.3)
                [buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]
                {
                  func main<ios18>(tensor<fp16, [1, 8, 1, 4]> x) {
                    tensor<fp16, [1, 8, 1, 4]> y = no_such_operation(x=x)[name=string("y")];
                  } -> (y);
                }

                """,
            weights: ANEWeightsBlob(constants: []).bytes,
            inputs: [MILBinding(name: "x", milIdentifier: "x", layout: .channelSequence(channels: 8, sequence: 4))],
            outputs: [MILBinding(name: "y", milIdentifier: "y", layout: .channelSequence(channels: 8, sequence: 4))])
        var caught: String?
        do {
            _ = try ANEModel(program: broken)
        } catch {
            if case .unsupportedOperation(_, let detail) = error { caught = detail }
        }
        #expect(caught?.contains("compile") == true, "got \(caught ?? "no error")")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a tensor of the wrong size is refused rather than truncated`() throws {
        // A short write would leave the tail of the surface holding the previous
        // token's activations, which produces output that looks almost right.
        let program = try MILLowering.lower(
            try GraphFixtures.singleNode(.identity, channels: 16, sequence: 8))
        let model = try ANEModel(program: program)
        #expect(throws: EngineError.self) { try model.write(Data(count: 4), toInput: 0) }
        #expect(throws: EngineError.self) { try model.write(Data(count: 16 * 8 * 2), toInput: 9) }
    }

    /// Little-endian fp16 bytes, spelled without reinterpreting storage.
    static func bytes(of values: [Float16]) -> Data {
        var data = Data(capacity: values.count * 2)
        for value in values {
            let pattern = value.bitPattern
            data.append(UInt8(truncatingIfNeeded: pattern))
            data.append(UInt8(truncatingIfNeeded: pattern >> 8))
        }
        return data
    }
}
