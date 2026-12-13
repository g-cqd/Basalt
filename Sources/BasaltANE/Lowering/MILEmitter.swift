import BasaltCore

struct MILEmitter {
    private(set) var statements: [String] = []

    private var literals: [String: String] = [:]

    var symbols: MILSymbolTable

    static let reservedIdentifiers = [
        "main", "const", "conv", "matmul", "identity", "add", "sub", "mul",
        "softmax", "layer_norm", "reduce_mean", "rsqrt", "exp", "abs", "relu",
        "sigmoid", "tanh", "gelu", "square", "program", "func", "tensor", "string",
        "bool", "fp16", "fp32", "int32", "uint64", "true", "false", "BLOBFILE"
    ]

    init() {
        symbols = MILSymbolTable(reserving: Self.reservedIdentifiers)
    }

    mutating func stringConstant(_ value: String, stem: String) -> String {
        literal(key: "string:\(value)", stem: stem) { identifier in
            "string \(identifier) = const()[name=string(\"\(identifier)\"), "
                + "val=string(\"\(value)\")];"
        }
    }

    mutating func boolConstant(_ value: Bool, stem: String) -> String {
        literal(key: "bool:\(value)", stem: stem) { identifier in
            "bool \(identifier) = const()[name=string(\"\(identifier)\"), val=bool(\(value))];"
        }
    }

    mutating func int32Constant(_ value: Int, stem: String) -> String {
        literal(key: "int32:\(value)", stem: stem) { identifier in
            "int32 \(identifier) = const()[name=string(\"\(identifier)\"), val=int32(\(value))];"
        }
    }

    mutating func int32VectorConstant(_ values: [Int], stem: String) -> String {
        let shape = ANETensorLayout.milShape([values.count])
        let body = values.map(String.init).joined(separator: ", ")
        return literal(key: "i32v:\(shape):\(body)", stem: stem) { identifier in
            "tensor<int32, \(shape)> \(identifier) = const()[name=string(\"\(identifier)\"), "
                + "val=tensor<int32, \(shape)>([\(body)])];"
        }
    }

    /// Values needing exponent notation are refused rather than guessed — an epsilon silently rendered 0.000000000 is a division by zero nobody can see in the text.
    mutating func floatConstant(
        _ value: Float, type: String, stem: String
    ) throws(EngineError) -> String {
        guard let spelling = Self.fixedPoint(value) else {
            throw refusal(
                "constant \(stem) = \(value) does not fit the fixed-point spelling this "
                    + "lowering uses; exponent notation is unverified on build "
                    + "\(ANEGraphConstraints.verifiedBuild)")
        }
        return literal(key: "\(type):\(spelling)", stem: stem) { identifier in
            "\(type) \(identifier) = const()[name=string(\"\(identifier)\"), "
                + "val=\(type)(\(spelling))];"
        }
    }

    mutating func blobConstant(identifier: String, dimensions: [Int], headerOffset: UInt64) {
        let type = "tensor<fp16, \(ANETensorLayout.milShape(dimensions))>"
        statements.append(
            "\(type) \(identifier) = const()[name=string(\"\(identifier)\"), val=\(type)"
                + "(BLOBFILE(path=string(\"\(Self.weightsPath)\"), "
                + "offset=uint64(\(headerOffset))))];")
    }

    /// Emits a per-channel (`axis = 0`) INT8 -> FP16 compile-time dequantized weight constant
    /// (`constexpr_affine_dequantize`), halving the resident blob footprint of quantized weights
    /// (`q8_0`, `.none(.int8)`) while keeping 1D `tensor<fp16, [Cout]>` scales along axis 0!
    mutating func affineDequantizeConstant(
        identifier: String, dimensions: [Int], quantizedOffset: UInt64, scaleOffset: UInt64
    ) {
        let fpType = "tensor<fp16, \(ANETensorLayout.milShape(dimensions))>"
        let qType = "tensor<int8, \(ANETensorLayout.milShape(dimensions))>"
        let scaleType = "tensor<fp16, [\(dimensions[0])]>"
        statements.append(
            "\(fpType) \(identifier) = constexpr_affine_dequantize()"
                + "[axis=int32(0), name=string(\"\(identifier)\"), "
                + "quantized_data=\(qType)(BLOBFILE(path=string(\"\(Self.weightsPath)\"), "
                + "offset=uint64(\(quantizedOffset)))), "
                + "scale=\(scaleType)(BLOBFILE(path=string(\"\(Self.weightsPath)\"), "
                + "offset=uint64(\(scaleOffset)))), zero_point=int8(0)];")
    }

    /// Emits a per-channel (`axis = 0`) INT4 -> FP16 hardware-dequantized weight constant
    /// (`constexpr_blockwise_shift_scale`), verified on M1 (`h13g`), M2 Pro (`h14s`), and M3 (`h15g`).
    /// Cuts weight footprint by 2× vs INT8 and 4× vs FP16 while using ANE's native 4-bit LUT banks.
    mutating func blockwiseInt4Constant(
        identifier: String, dimensions: [Int], quantizedOffset: UInt64, scaleOffset: UInt64
    ) {
        let shape = ANETensorLayout.milShape(dimensions)
        let scaleShape = ANETensorLayout.milShape([dimensions[0], 1, 1, 1])
        let dataID = symbols.identifier(for: "\(identifier)_d4")
        let scaleID = symbols.identifier(for: "\(identifier)_s4")
        let dataType = "tensor<int4, \(shape)>"
        let scaleType = "tensor<fp16, \(scaleShape)>"
        let dataBlob =
            "BLOBFILE(path=string(\"\(Self.weightsPath)\"), offset=uint64(\(quantizedOffset)))"
        let scaleBlob =
            "BLOBFILE(path=string(\"\(Self.weightsPath)\"), offset=uint64(\(scaleOffset)))"
        statements.append(
            "\(dataType) \(dataID) = const()[name=string(\"\(dataID)\"), "
                + "val=\(dataType)(\(dataBlob))];")
        statements.append(
            "\(scaleType) \(scaleID) = const()[name=string(\"\(scaleID)\"), "
                + "val=\(scaleType)(\(scaleBlob))];")
        statements.append(
            "tensor<fp16, \(shape)> \(identifier) = constexpr_blockwise_shift_scale("
                + "data=\(dataID), scale=\(scaleID))[name=string(\"\(identifier)\")];")
    }

    /// `@model_path` resolves against the bundle directory the runtime materialises.
    static let weightsPath = "@model_path/weights/weight.bin"

    mutating func operation(
        _ name: String, result: String, dimensions: [Int], arguments: [(String, String)]
    ) {
        let type = "tensor<fp16, \(ANETensorLayout.milShape(dimensions))>"
        let list = arguments.map { "\($0.0)=\($0.1)" }.joined(separator: ",")
        statements.append("\(type) \(result) = \(name)(\(list))[name=string(\"\(result)\")];")
    }

    mutating func writeState(state: String, data: String) {
        statements.append("write_state(input=\(state), data=\(data));")
    }

    /// The shorter of two verified-to-compile buildInfo dictionaries; the published examples' longer one also compiles but carries nothing the compiler reads.
    func program(signature: [String], returns: [String], opset: String = "ios18") -> String {
        var text = "program(1.3)\n"
        text += "[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n"
        text += "{\n"
        text += "  func main<\(opset)>(\(signature.joined(separator: ", "))) {\n"
        for statement in statements { text += "    \(statement)\n" }
        text += "  } -> (\(returns.joined(separator: ", ")));\n"
        text += "}\n"
        return text
    }

    private mutating func literal(
        key: String, stem: String, build: (String) -> String
    ) -> String {
        if let existing = literals[key] { return existing }
        let identifier = symbols.temporary(stem)
        literals[key] = identifier
        statements.append(build(identifier))
        return identifier
    }

    /// Hand-rolled rather than String(format:) — %f goes through the C locale, so a decimal-comma locale emits 0,00001, a MIL parse error nowhere near the machine it was written on.
    static func fixedPoint(_ value: Float) -> String? {
        let fractionDigits = 1_000_000_000.0
        let scaled = (Double(value) * fractionDigits).rounded()
        guard scaled.isFinite, Swift.abs(scaled) < 9.2e18 else { return nil }
        guard value == 0 || scaled != 0 else { return nil }
        let magnitude = UInt64(Swift.abs(scaled))
        var fraction = String(magnitude % 1_000_000_000)
        fraction = String(repeating: "0", count: 9 - fraction.count) + fraction
        while fraction.count > 1 && fraction.hasSuffix("0") { fraction.removeLast() }
        return (scaled < 0 ? "-" : "") + "\(magnitude / 1_000_000_000).\(fraction)"
    }
}
