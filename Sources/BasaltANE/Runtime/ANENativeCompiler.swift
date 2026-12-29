import BasaltCore
import CBasaltANE

public import struct Foundation.Data

/// Target Apple Neural Engine microarchitecture for HWX compilation and caching (`h13g..h18g`).
public enum ANEArchitecture: Int32, Sendable, Equatable {
    case h13g = 4
    case h14g = 5
    case h15g = 6
    case h16g = 7
    case h17g = 9
    case h18 = 10
    case h18g = 11

    /// Whether this generation uses the `0x0b` dual-page `__TEXT,__text` + `__RUNTIME` HWX layout (M6 `h18g` / A20 `h19`).
    public var isDualPageHWX: Bool { self == .h18g }

    /// Whether Basalt's in-process ARM64 NEON dense HWX emitter supports direct emission on this generation.
    public var supportsNativeDenseNEONEmit: Bool { self == .h14g || self == .h15g }

    /// Detects the host Neural Engine generation at runtime via `_ANEDeviceInfo`.
    public static func host() -> ANEArchitecture? {
        ANEArchitecture(rawValue: basalt_ane_hwx_host_arch())
    }

    /// Parses an ANE subtype string (e.g. `"h14s"`, `"h16g"`, `"h17s"`, `"h18g"`, `"h19p"`).
    public static func parse(_ subtype: String) -> ANEArchitecture? {
        let code: Int32 = subtype.withCString { cstr in
            unsafe basalt_ane_hwx_parse_arch(cstr)
        }
        return ANEArchitecture(rawValue: code)
    }
}

/// Native weight representation packed directly into the ANE's 16-bank `__KERN_0` layout.
public enum ANENativeWeightFormat: Int32, Sendable, Equatable {
    case fp16 = 0
    case int8 = 1
    case int4 = 2
}

/// Hardware-fused post-linear activation executed inside the same ANE dense task descriptor.
public enum ANEFusedActivation: Int32, Sendable, Equatable {
    case none = 0
    case relu = 1
    case sigmoid = 2
    case tanh = 3
    case silu = 4
    case customLUT = 5
    case geluTanh = 6
    case gelu = 7
}

/// Errors produced by native NEON HWX compilation or precompiled driver loading.
public enum ANENativeCompilerError: Error, Sendable, Equatable {
    case unsupportedHostArchitecture
    case invalidShape(cin: Int, cout: Int, sequence: Int)
    case missingScales
    case missingCustomLUT
    case invalidWeightLength(expected: Int, actual: Int)
    case compilerFailed(status: Int32)
}

/// Native ARM64 NEON compiler that emits complete, driver-loadable ANE HWX executables
/// (`0xBEEFFACE` Mach-O) directly from row-major weights for both Apple M2 (`h14g`/`h14s`)
/// and Apple M3 (`h15g`) — bypassing MIL text generation and Apple's `ANECCompile` service.
@safe public enum ANENativeCompiler {
    /// Emits a complete HWX binary for a dense linear projection `Y = act(W @ X)` with shape
    /// `X: [1, cin, 1, sequence]` -> `Y: [1, cout, 1, sequence]` (fp16 channel-first IOSurface).
    public static func compileDense(
        architecture: ANEArchitecture? = nil,
        cin: Int,
        cout: Int,
        sequence: Int,
        weightFormat: ANENativeWeightFormat,
        activation: ANEFusedActivation = .none,
        weights: Data,
        scalesFP16: [UInt16]? = nil,
        customLUT128: Data? = nil
    ) throws(ANENativeCompilerError) -> Data {
        // @dl:accept -- BasaltANE and standalone BasaltSilicon validate dense HWX bounds independently to keep BasaltSilicon zero-dep
        guard let target = architecture ?? ANEArchitecture.host(), target.supportsNativeDenseNEONEmit else {
            // @dl:accept -- shape guard mirrors matchNativeDenseSpec validation
            throw .unsupportedHostArchitecture
        }
        guard cin >= 64, cin.isMultiple(of: 64), cout >= 64, cout.isMultiple(of: 64), cout != 128,
            sequence >= 16, sequence <= 128, sequence.isMultiple(of: 16)
        else {
            throw .invalidShape(cin: cin, cout: cout, sequence: sequence)
        }
        let expectedWeightBytes: Int
        switch weightFormat {
            case .fp16: expectedWeightBytes = cin * cout * 2
            case .int8: expectedWeightBytes = cin * cout
            case .int4: expectedWeightBytes = (cin * cout) / 2
        }
        guard weights.count == expectedWeightBytes else {
            throw .invalidWeightLength(expected: expectedWeightBytes, actual: weights.count)
        }
        if weightFormat != .fp16 {
            guard let scales = scalesFP16, scales.count == cout else {
                throw .missingScales
            }
        }
        if activation == .customLUT {
            guard let lut = customLUT128, lut.count == 128 else { throw .missingCustomLUT }
        }

        let capacity = basalt_ane_hwx_estimate_bytes(
            Int32(cin), Int32(cout), Int32(sequence), weightFormat.rawValue, activation.rawValue
        )
        let weightsData = weights
        // @dl:accept -- BasaltANE and standalone BasaltSilicon both invoke basalt_ane_hwx_compile_dense directly without a cross-module dependency
        var output = Data(count: capacity)
        var writtenBytes = 0
        let status: Int32 = unsafe weightsData.withUnsafeBytes { weightBuf in
            unsafe output.withUnsafeMutableBytes { outBuf in
                guard let wPtr = weightBuf.baseAddress,
                    let oPtr = unsafe outBuf.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else {
                    return 1
                }
                func invoke(_ scalePtr: UnsafePointer<UInt16>?, _ lutPtr: UnsafePointer<UInt8>?) -> Int32 {
                    unsafe basalt_ane_hwx_compile_dense(
                        target.rawValue, Int32(cin), Int32(cout), Int32(sequence),
                        weightFormat.rawValue, activation.rawValue,
                        wPtr, scalePtr, lutPtr,
                        oPtr, capacity, &writtenBytes)
                }
                func withLUT(_ scalePtr: UnsafePointer<UInt16>?) -> Int32 {
                    if let lut = customLUT128 {
                        return unsafe lut.withUnsafeBytes { lutBuf in
                            unsafe invoke(scalePtr, lutBuf.baseAddress?.assumingMemoryBound(to: UInt8.self))
                        }
                    }
                    return unsafe invoke(scalePtr, nil)
                }
                if let scales = scalesFP16 {
                    return scales.withUnsafeBufferPointer { scaleBuf in unsafe withLUT(scaleBuf.baseAddress) }
                }
                return withLUT(nil)
            }
        }
        guard status == 0 else {
            throw .compilerFailed(status: status)
        }
        output.count = writtenBytes
        return output
    }

    /// Compiles and loads a native dense linear shader directly into `aned` with zero Apple MIL
    /// compilation, returning a ready-to-evaluate `ANEModel` backed by mapped direct IOSurfaces.
    static func loadDense(
        cin: Int,
        cout: Int,
        sequence: Int,
        weightFormat: ANENativeWeightFormat,
        activation: ANEFusedActivation = .none,
        weights: Data,
        scalesFP16: [UInt16]? = nil,
        customLUT128: Data? = nil
    ) throws -> ANEModel {
        let hwx = try compileDense(
            cin: cin, cout: cout, sequence: sequence,
            weightFormat: weightFormat, activation: activation,
            weights: weights, scalesFP16: scalesFP16, customLUT128: customLUT128
        )
        let inLayout = ANETensorLayout.channelSequence(channels: cin, sequence: sequence)
        let outLayout = ANETensorLayout.channelSequence(channels: cout, sequence: sequence)
        let inputs = [MILBinding(name: "x", milIdentifier: "x", layout: inLayout)]
        let outputs = [MILBinding(name: "y", milIdentifier: "y", layout: outLayout)]
        return try ANEModel(precompiledHWX: hwx, inputs: inputs, outputs: outputs)
    }

    /// Attempts to compile a single-projection (or projection + fused Sigmoid/Tanh/SiLU)
    /// `ComputeGraph` directly through our ARM64 NEON HWX compiler, completely bypassing MIL text
    /// emission and Apple's `ANECCompile` service (~10×–25× faster compile+load).
    ///
    /// Strictly gated to architectures where `ANEHWXCache.isSupportedOnHost` verified precompiled
    /// driver execution (`h14g`/`h14s` M2 family and `h15g` M3 family); returns `nil` for all
    /// unsupported hosts (e.g. M1 `h13g`) or non-matching graph topologies.
    static func tryCompileNativeDense(
        graph: ComputeGraph,
        backend: BackendIdentifier,
        coveredNodes: Range<Int>,
        dispatchOverheadSeconds: Double
    ) -> ANECompiledGraph? {
        guard ANEHWXCache.isSupportedOnHost,
            let spec = matchNativeDenseSpec(graph),
            let packed = packNativeWeights(spec.weights, cin: spec.cin, cout: spec.cout),
            let hwx = try? compileDense(
                cin: spec.cin, cout: spec.cout, sequence: spec.sequence,
                weightFormat: packed.format, activation: spec.activation,
                weights: packed.data, scalesFP16: packed.scales)
        else {
            return nil
        }
        let inBinding = MILBinding(
            name: graph.inputs[0].name, milIdentifier: "x", layout: spec.inLayout)
        let outBinding = MILBinding(
            name: graph.outputs[0].name, milIdentifier: "y", layout: spec.outLayout)
        let syntheticProgram = MILProgram(
            text: "", weights: Data(), inputs: [inBinding], outputs: [outBinding])
        return try? ANECompiledGraph(
            precompiledHWX: hwx,
            program: syntheticProgram,
            backend: backend,
            coveredNodes: coveredNodes,
            dispatchOverheadSeconds: dispatchOverheadSeconds)
    }

    private struct NativeDenseSpec {
        let cin: Int
        let cout: Int
        let sequence: Int
        let inLayout: ANETensorLayout
        let outLayout: ANETensorLayout
        let weights: TensorView
        let activation: ANEFusedActivation
    }

    private static func matchNativeDenseSpec(_ graph: ComputeGraph) -> NativeDenseSpec? {
        guard graph.inputs.count == 1, graph.outputs.count == 1,
            graph.nodes.count == 1 || graph.nodes.count == 2
        else { return nil }

        let matmulNode = graph.nodes[0]
        guard matmulNode.operation == .matmul,
            matmulNode.attributes.transposeRight == true,
            matmulNode.inputs.count == 2,
            matmulNode.inputs[0] == graph.inputs[0].name,
            let weightView = graph.constants[matmulNode.inputs[1]],
            let activation = matchFusedActivation(graph, matmulOutput: matmulNode.output.name)
        else { return nil }

        guard let inLayout = try? ANETensorLayout.classify(graph.inputs[0].shape, of: "x"),
            let outLayout = try? ANETensorLayout.classify(graph.outputs[0].shape, of: "y"),
            case .channelSequence(let cin, let seqIn) = inLayout,
            case .channelSequence(let cout, let seqOut) = outLayout,
            seqIn == seqOut, cin >= 64, cin.isMultiple(of: 64),
            cout >= 64, cout.isMultiple(of: 64), cout != 128,
            seqIn >= 16, seqIn <= 128, seqIn.isMultiple(of: 16)
        else { return nil }

        return NativeDenseSpec(
            cin: cin, cout: cout, sequence: seqIn,
            inLayout: inLayout, outLayout: outLayout,
            weights: weightView, activation: activation)
    }

    private static func matchFusedActivation(
        _ graph: ComputeGraph, matmulOutput: String
    ) -> ANEFusedActivation? {
        if graph.nodes.count == 1 {
            return matmulOutput == graph.outputs[0].name ? ANEFusedActivation.none : nil
        }
        let actNode = graph.nodes[1]
        guard actNode.inputs.count == 1, actNode.inputs[0] == matmulOutput,
            actNode.output.name == graph.outputs[0].name
        else { return nil }
        switch actNode.operation {
            case .silu: return .silu
            case .sigmoid: return .sigmoid
            case .tanh: return .tanh
            case .geluTanh: return .geluTanh
            case .gelu: return .gelu
            default: return nil
        }
    }

    private static func packNativeWeights(
        _ weightView: TensorView, cin: Int, cout: Int
    ) -> (format: ANENativeWeightFormat, data: Data, scales: [UInt16]?)? {
        switch weightView.quantisation {
            case .none(.float16):
                guard weightView.bytes.count == cin * cout * 2 else { return nil }
                return (.fp16, weightView.bytes, nil)
            case .q4_0, .q4_1, .q4_K, .iq4_NL, .iq4_XS:
                guard
                    let q4 = try? ANEFullTransformerProgram.Builder.packInt4PerChannel(
                        weightView, outC: cout, inC: cin)
                else { return nil }
                return (.int4, q4.quantised, q4.scales)
            case .q8_0, .none(.int8):
                guard
                    let q8 = try? ANEFullTransformerProgram.Builder.packInt8PerChannelBits(
                        weightView, outC: cout, inC: cin)
                else { return nil }
                return (.int8, q8.quantised, q8.scales)
            default:
                return nil
        }
    }

    /// Builds a 128-byte Apple ANE piecewise-linear activation LUT over `[-8, +8]` (33 knots, step 0.5) for
    /// `.customLUT`. Outside `[-8, +8]`, hardware applies linear extrapolation (`slope * x + intercept`), clamped to
    /// `yMin` / `yMax` past `xMin` / `xMax`.
    public static func buildLUT128(
        xMin: Float = -8, xMax: Float = .infinity,
        yMin: Float = 0, yMax: Float = .infinity,
        leftSlope: Float = 0, leftIntercept: Float = 0,
        rightSlope: Float = 1, rightIntercept: Float = 0,
        evaluate: (Float) -> Float
    ) -> Data {
        let knots: [UInt16] = (0 ..< 33).map { Float16(evaluate(-8.0 + 0.5 * Float($0))).bitPattern }
        var out = Data(count: 128)
        knots.withUnsafeBufferPointer { kBuf in
            unsafe out.withUnsafeMutableBytes { oBuf in
                guard let kPtr = kBuf.baseAddress,
                    let oPtr = unsafe oBuf.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return }
                unsafe basalt_ane_hwx_build_lut128(
                    kPtr, Float16(xMin).bitPattern, Float16(xMax).bitPattern,
                    Float16(yMin).bitPattern, Float16(yMax).bitPattern,
                    Float16(leftSlope).bitPattern, Float16(leftIntercept).bitPattern,
                    Float16(rightSlope).bitPattern, Float16(rightIntercept).bitPattern, oPtr)
            }
        }
        return out
    }
}
