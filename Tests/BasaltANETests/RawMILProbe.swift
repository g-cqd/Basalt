import BasaltCore

import struct Foundation.Data

@testable import BasaltANE

/// Compiles raw MIL text on the accelerator, so that a spelling can be
/// established before anything is written to emit it.
///
/// **Why this is separate from ``MILLowering``.** The lowering can only emit
/// spellings someone already knew were accepted, so using it to find out what is
/// accepted is circular. This type takes statements as strings, packs whatever
/// constants they name, compiles, evaluates and reads the numbers back — sharing
/// nothing with the lowering but the weights-blob layout and the surface
/// geometry, both of which are ``BasaltANE``'s public types and are themselves
/// checked elsewhere.
///
/// It is the harness the op-support table is measured with, and it is worth
/// keeping: every constant in ``ANEGraphConstraints`` is specific to one OS
/// build, and on the next one this re-measures them in about a second per
/// spelling.
struct RawMILProbe {
    /// What the machine said about one spelling.
    enum Outcome: Sendable, Equatable {
        /// Compiled, evaluated, and these are the values it produced.
        case accepted([String: [Float]])
        /// `ANECCompile() FAILED`, which is the only diagnostic there is.
        case rejectedAtCompile(String)
        /// Compiled and then failed inside the request — the worse outcome, and
        /// the one a compile-only check would ship.
        case rejectedAtEvaluate(String)

        var compiles: Bool {
            if case .rejectedAtCompile = self { false } else { true }
        }

        var values: [String: [Float]]? {
            if case .accepted(let values) = self { values } else { nil }
        }
    }

    /// One edge of a probed program, in MIL dimension order.
    struct Edge: Sendable {
        let name: String
        let dimensions: [Int]
        /// Values to write, or `nil` for an output.
        var values: [Float]?

        init(_ name: String, _ dimensions: [Int], values: [Float]? = nil) {
            self.name = name
            self.dimensions = dimensions
            self.values = values
        }
    }

    /// A constant the statements name, packed into the weights blob.
    struct Constant: Sendable {
        let name: String
        let dimensions: [Int]
        let values: [Float]

        init(_ name: String, _ dimensions: [Int], _ values: [Float]) {
            self.name = name
            self.dimensions = dimensions
            self.values = values
        }
    }

    /// Compiles and runs one program.
    ///
    /// Constants are declared first, in the order given, then `statements`.
    /// Inputs and outputs are bound by name, so the ASCII surface ordering is
    /// handled by ``MILProgram`` rather than by whoever writes a candidate.
    ///
    /// - Complexity: one model compile — hundreds of milliseconds — plus one
    ///   dispatch.
    static func run(
        statements: [String], inputs: [Edge], outputs: [Edge], constants: [Constant] = []
    ) throws -> Outcome {
        let blob = ANEWeightsBlob(
            constants: constants.map { (name: $0.name, bytes: fp16($0.values)) })
        var body: [String] = []
        for constant in constants {
            guard let offset = blob.headerOffset(of: constant.name) else {
                throw EngineError.missingTensor(name: constant.name)
            }
            let type = "tensor<fp16, \(ANETensorLayout.milShape(constant.dimensions))>"
            body.append(
                "\(type) \(constant.name) = const()[name=string(\"\(constant.name)\"), "
                    + "val=\(type)(BLOBFILE(path=string(\"\(MILEmitter.weightsPath)\"), "
                    + "offset=uint64(\(offset))))];")
        }
        body += statements

        func binding(_ edge: Edge) throws -> MILBinding {
            MILBinding(
                name: edge.name, milIdentifier: edge.name,
                layout: try ANETensorLayout.classify(milDimensions: edge.dimensions, of: edge.name))
        }
        let inputBindings = try inputs.map(binding).sorted(by: MILBinding.precedes)
        let outputBindings = try outputs.map(binding).sorted(by: MILBinding.precedes)

        var text = "program(1.3)\n"
        text += "[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n{\n"
        let signature = inputs.map {
            "tensor<fp16, \(ANETensorLayout.milShape($0.dimensions))> \($0.name)"
        }
        text += "  func main<ios18>(\(signature.joined(separator: ", "))) {\n"
        for statement in body { text += "    \(statement)\n" }
        text += "  } -> (\(outputs.map(\.name).joined(separator: ", ")));\n}\n"

        let program = MILProgram(
            text: text, weights: blob.bytes, inputs: inputBindings, outputs: outputBindings)
        let model: ANEModel
        do {
            model = try ANEModel(program: program)
        } catch {
            return .rejectedAtCompile(Self.detail(of: error))
        }
        do {
            for (index, binding) in inputBindings.enumerated() {
                let supplied = inputs.first { $0.name == binding.name }?.values
                let values = supplied ?? Self.ramp(binding.layout.elementCount)
                try model.write(fp16(values), toInput: index)
            }
            try model.evaluate()
            var produced: [String: [Float]] = [:]
            for (index, binding) in outputBindings.enumerated() {
                var tensor = MutableTensor(
                    dataType: .float16, shape: try TensorShape([binding.layout.elementCount]))
                try model.read(output: index, into: &tensor)
                produced[binding.name] = try tensor.toFloat32Array()
            }
            return .accepted(produced)
        } catch {
            return .rejectedAtEvaluate(Self.detail(of: error))
        }
    }

    /// Worst absolute disagreement as a fraction of the reference's own range —
    /// the same metric ``ANENumericalVerificationTests`` uses, for the same
    /// reason: per-element relative error is meaningless next to a cancellation.
    ///
    /// - Complexity: O(*n*).
    static func worstError(_ produced: [Float], _ reference: [Float]) -> Double {
        guard produced.count == reference.count else { return .infinity }
        var largestReference = 0.0
        var largestError = 0.0
        for index in reference.indices {
            largestReference = Swift.max(largestReference, Swift.abs(Double(reference[index])))
            largestError = Swift.max(
                largestError, Swift.abs(Double(produced[index]) - Double(reference[index])))
        }
        return largestError / Swift.max(largestReference, 1e-6)
    }

    /// Deterministic, bounded, exactly fp16-representable activations.
    static func ramp(_ count: Int) -> [Float] {
        (0 ..< count).map { Float(($0 &* 7 &+ 3) % 17 - 8) / 4 }
    }

    /// fp16 bytes, little-endian, without reinterpreting any storage.
    static func fp16(_ values: [Float]) -> Data {
        var data = Data(capacity: values.count * 2)
        for value in values {
            let pattern = Float16(value).bitPattern
            data.append(UInt8(truncatingIfNeeded: pattern))
            data.append(UInt8(truncatingIfNeeded: pattern >> 8))
        }
        return data
    }

    private static func detail(of error: some Error) -> String {
        guard case .unsupportedOperation(_, let operation) = error as? EngineError else {
            return "\(error)"
        }
        return operation
    }
}

// MARK: - Literal constants the probed statements need

extension RawMILProbe {
    static func int32Vector(_ name: String, _ values: [Int]) -> String {
        let shape = ANETensorLayout.milShape([values.count])
        let body = values.map(String.init).joined(separator: ", ")
        return "tensor<int32, \(shape)> \(name) = const()[name=string(\"\(name)\"), "
            + "val=tensor<int32, \(shape)>([\(body)])];"
    }

    static func boolVector(_ name: String, _ values: [Bool]) -> String {
        let shape = ANETensorLayout.milShape([values.count])
        let body = values.map { $0 ? "true" : "false" }.joined(separator: ", ")
        return "tensor<bool, \(shape)> \(name) = const()[name=string(\"\(name)\"), "
            + "val=tensor<bool, \(shape)>([\(body)])];"
    }

    static func scalar(_ type: String, _ name: String, _ value: String) -> String {
        "\(type) \(name) = const()[name=string(\"\(name)\"), val=\(type)(\(value))];"
    }

    static func statement(_ dimensions: [Int], _ result: String, _ call: String) -> String {
        "tensor<fp16, \(ANETensorLayout.milShape(dimensions))> \(result) = \(call)"
            + "[name=string(\"\(result)\")];"
    }
}
