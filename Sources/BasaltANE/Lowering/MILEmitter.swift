import BasaltCore

/// Assembles MIL text one statement at a time, and owns the small literal
/// constants the dialect needs.
///
/// Split from ``MILLowering`` because the two jobs have different failure modes:
/// this type is spelling — quoting, shape formatting, deduplication — and gets
/// its correctness from golden strings; the lowering is semantics, and gets its
/// correctness from an oracle.
struct MILEmitter {
    /// Statements in emission order.
    private(set) var statements: [String] = []

    /// Literal constants already declared, keyed by their value spelling so the
    /// convolution preamble is emitted once however many convolutions follow.
    private var literals: [String: String] = [:]

    /// Names in use.
    var symbols: MILSymbolTable

    /// Identifiers this emitter may produce for literals, plus the dialect's own
    /// keywords, reserved so a graph value called `add` cannot shadow one.
    static let reservedIdentifiers = [
        "main", "const", "conv", "matmul", "identity", "add", "sub", "mul",
        "softmax", "layer_norm", "reduce_mean", "rsqrt", "exp", "abs", "relu",
        "sigmoid", "tanh", "gelu", "square", "program", "func", "tensor", "string",
        "bool", "fp16", "fp32", "int32", "uint64", "true", "false", "BLOBFILE",
    ]

    init() {
        symbols = MILSymbolTable(reserving: Self.reservedIdentifiers)
    }

    // MARK: - Literal constants

    /// Declares `string <id> = const()[…, val=string("…")]`, deduplicated.
    mutating func stringConstant(_ value: String, stem: String) -> String {
        literal(key: "string:\(value)", stem: stem) { identifier in
            "string \(identifier) = const()[name=string(\"\(identifier)\"), "
                + "val=string(\"\(value)\")];"
        }
    }

    /// Declares `bool <id> = const()[…]`, deduplicated.
    mutating func boolConstant(_ value: Bool, stem: String) -> String {
        literal(key: "bool:\(value)", stem: stem) { identifier in
            "bool \(identifier) = const()[name=string(\"\(identifier)\"), val=bool(\(value))];"
        }
    }

    /// Declares `int32 <id> = const()[…]`, deduplicated.
    mutating func int32Constant(_ value: Int, stem: String) -> String {
        literal(key: "int32:\(value)", stem: stem) { identifier in
            "int32 \(identifier) = const()[name=string(\"\(identifier)\"), val=int32(\(value))];"
        }
    }

    /// Declares `tensor<int32, [n]> <id> = const()[…]`, deduplicated.
    mutating func int32VectorConstant(_ values: [Int], stem: String) -> String {
        let shape = ANETensorLayout.milShape([values.count])
        let body = values.map(String.init).joined(separator: ", ")
        return literal(key: "i32v:\(shape):\(body)", stem: stem) { identifier in
            "tensor<int32, \(shape)> \(identifier) = const()[name=string(\"\(identifier)\"), "
                + "val=tensor<int32, \(shape)>([\(body)])];"
        }
    }

    /// Declares a scalar float constant, deduplicated.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` when
    ///   the value will not fit the fixed-point spelling. Exponent notation was
    ///   never verified against this compiler, so a value needing it is refused
    ///   rather than emitted on a guess: an epsilon silently rendered
    ///   `0.000000000` is a division by zero nobody can see in the text.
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

    /// Declares a constant read from the weights blob.
    ///
    /// - Parameter headerOffset: the offset of the tensor's *header*. Pointing
    ///   `BLOBFILE` at the data instead compiles and returns wrong numbers.
    mutating func blobConstant(identifier: String, dimensions: [Int], headerOffset: UInt64) {
        let type = "tensor<fp16, \(ANETensorLayout.milShape(dimensions))>"
        statements.append(
            "\(type) \(identifier) = const()[name=string(\"\(identifier)\"), val=\(type)"
                + "(BLOBFILE(path=string(\"\(Self.weightsPath)\"), "
                + "offset=uint64(\(headerOffset))))];")
    }

    /// The key the descriptor's weights dictionary uses. `@model_path` resolves
    /// against the bundle directory the runtime materialises.
    static let weightsPath = "@model_path/weights/weight.bin"

    // MARK: - Operations

    /// Emits `<type> <result> = <operation>(<arguments>)[name=string("<result>")];`.
    mutating func operation(
        _ name: String, result: String, dimensions: [Int], arguments: [(String, String)]
    ) {
        let type = "tensor<fp16, \(ANETensorLayout.milShape(dimensions))>"
        let list = arguments.map { "\($0.0)=\($0.1)" }.joined(separator: ",")
        statements.append("\(type) \(result) = \(name)(\(list))[name=string(\"\(result)\")];")
    }

    // MARK: - Assembly

    /// Wraps the statements in a program and a procedure.
    ///
    /// The header is the shorter of the two `buildInfo` dictionaries verified to
    /// compile; the longer one from the published examples also works and
    /// carries nothing the compiler reads.
    ///
    /// - Complexity: O(*statements*).
    func program(signature: [String], returns: [String]) -> String {
        var text = "program(1.3)\n"
        text += "[buildInfo = dict<string, string>({{\"coremltools-version\", \"9.0\"}})]\n"
        text += "{\n"
        text += "  func main<ios18>(\(signature.joined(separator: ", "))) {\n"
        for statement in statements { text += "    \(statement)\n" }
        text += "  } -> (\(returns.joined(separator: ", ")));\n"
        text += "}\n"
        return text
    }

    /// Emits a literal constant once and returns its identifier on every call.
    private mutating func literal(
        key: String, stem: String, build: (String) -> String
    ) -> String {
        if let existing = literals[key] { return existing }
        let identifier = symbols.temporary(stem)
        literals[key] = identifier
        statements.append(build(identifier))
        return identifier
    }

    /// Renders a float in plain decimal, which is the only spelling verified
    /// against this compiler.
    ///
    /// Hand-rolled rather than `String(format:)` for one reason that would
    /// otherwise be a field bug: `%f` goes through the C locale, and on a system
    /// whose locale uses a decimal comma the emitted `0,00001` is a MIL parse
    /// error thousands of miles from the machine it was written on. Integer
    /// arithmetic has no locale.
    ///
    /// - Returns: `nil` when the value needs more range than nine fractional
    ///   digits and 19 integral ones can carry.
    /// - Complexity: O(1).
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
