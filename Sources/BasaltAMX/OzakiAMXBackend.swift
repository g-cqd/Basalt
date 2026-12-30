import AemiKernel
public import BasaltCore
import CBasaltAMX
import Foundation

/// Selectable exact-accumulation `ComputeBackend` implementing Ozaki-II RNS GEMM emulation
/// (Mazumder, Calotoiu & Hoefler, arXiv:2609.37693, 2026) over Apple Silicon's hardware-verified
/// `int8 × int8 -> int32` AMX `matint` array (`16 × 64` int32 tile, 1,024 int8 MACs/instruction).
///
/// Decomposes floating-point matrices `A` (`rows × inner`) and `W` (`columns × inner`) into
/// per-row / per-column exponent-scaled integers, reduces them modulo `N` pairwise-coprime moduli
/// `m_i <= 256` chosen by `OzakiRNSScheme.solve(targetBits:inner:)`, executes `N` exact `Int8` AMX
/// GEMMs (with weight residue panels cached across calls!), and reconstructs exact `Double` sums
/// via Garner's mixed-radix CRT before rounding once to `Float`.
public struct OzakiAMXBackend: ComputeBackend, ProbeableBackend {
    public enum PrecisionTier: Sendable, Equatable {
        /// 4 moduli (`[256, 255, 253, 251]`, ~31.97 bits > IEEE-754 FP32's 24-bit mantissa).
        case fp32Exact
        /// 5 moduli (`[256, 255, 253, 251, 247]`, ~39.92 bits extended dynamic range).
        case extended38Bit
        /// 7 moduli (`[256, 255, 253, 251, 247, 241, 239]`, ~55.74 bits > IEEE-754 FP64's 53-bit mantissa).
        case fp64Exact
        /// Custom target mantissa bit budget solved combinatorially.
        case customBits(Int)

        public var targetBits: Int {
            switch self {
                case .fp32Exact: 28
                case .extended38Bit: 36
                case .fp64Exact: 53
                case .customBits(let b): b
            }
        }
    }

    public static let backendIdentifier: BackendIdentifier = "cpu.amx.ozaki"

    public var identifier: BackendIdentifier { Self.backendIdentifier }
    public let capabilities: BackendCapabilities
    public let tier: PrecisionTier

    private final class CachedModulusPanels: Sendable {
        struct Key: Hashable {
            let base: UInt
            let length: Int
            let columns: Int
            let inner: Int
            let targetBits: Int
        }
        struct Entry: Sendable {
            let scheme: OzakiRNSScheme
            let colScales: [Double]
            let panels: [PackedPanels]
        }
        let store = Lock<[Key: Entry]>([:])
    }

    private let cache = CachedModulusPanels()

    public init(tier: PrecisionTier = .fp32Exact, calibration: CalibrationProfile = .unmeasured) {
        self.tier = tier
        let memory = HardwareProbe.physicalMemoryBytes
        capabilities = BackendCapabilities(
            supportedKinds: [.gemm, .gemv],
            supportedActivationTypes: [.float32, .float16],
            supportedQuantisations: QuantisationScheme.ggufSchemes.union([
                .none(.float32), .none(.float16), .none(.bfloat16),
                .mlxAffine(bits: 4, groupSize: 64), .mlxAffine(bits: 4, groupSize: 32),
                .mlxAffine(bits: 8, groupSize: 64)
            ]),
            maxWorkingSetBytes: memory,
            maxAllocationBytes: memory,
            execution: .perCluster(
                clusterCount: HardwareProbe.performanceClusterCount, unitsPerCluster: 1),
            preferredThreadCount: 1,
            affinity: .computeBound,
            performance: calibration[Self.backendIdentifier]
                ?? .unmeasured(provenance: "Ozaki-II RNS exact-accumulation AMX backend"))
    }

    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        guard camx_available() else {
            return .unavailable(
                reason: "AMX is unavailable on \(HardwareProbe.machineModel); OzakiAMXBackend requires AMX matint")
        }
        return .available(OzakiAMXBackend(tier: .fp32Exact, calibration: calibration))
    }

    public func estimatedCost(of operation: OperationDescriptor) -> OperationCost? {
        guard operation.kind == .gemm || operation.kind == .gemv else { return nil }
        guard capabilities.supports(operation) else { return nil }
        if let seconds = capabilities.performance.estimatedSeconds(for: operation) {
            return OperationCost(
                backend: identifier, estimatedSeconds: seconds, isMeasured: true,
                affinity: capabilities.affinity)
        }
        return OperationCost(
            backend: identifier, estimatedSeconds: .infinity, isMeasured: false,
            affinity: capabilities.affinity)
    }

    /// Quantizes each row of `matrix` (`rows × cols`) to signed integers bounded so that
    /// `inner * maxIntA * maxIntB < M / 2`, choosing power-of-two scale `2^e` per row (`§2.2`, Eq. 2–3)
    /// so zero mantissa rounding occurs when `bits >= 24` for FP32 inputs!
    static func quantizeRows(
        _ values: [Float], rows: Int, cols: Int, truncBits: Int
    ) -> (integers: [Int64], scales: [Double]) {
        var ints = [Int64](repeating: 0, count: rows * cols)
        var scales = [Double](repeating: 0, count: rows)
        let maxMag = Double((Int64(1) << truncBits) - 1)
        for r in 0 ..< rows {
            let base = r * cols
            var rowPeak = 0.0
            for c in 0 ..< cols {
                let a = abs(Double(values[base + c]))
                if a > rowPeak { rowPeak = a }
            }
            guard rowPeak > 0 else { continue }
            let expShift = floor(log2(maxMag / rowPeak))
            let mul = exp2(expShift)
            scales[r] = exp2(-expShift)
            for c in 0 ..< cols {
                let scaled = (Double(values[base + c]) * mul).rounded(.toNearestOrEven)
                if scaled.isFinite, scaled >= -maxMag, scaled <= maxMag {
                    ints[base + c] = Int64(scaled)
                } else {
                    ints[base + c] = 0
                }
            }
        }
        return (ints, scales)
    }

    /// Computes `(bitsA, bitsB)` so `cols * (2^bitsA - 1) * (2^bitsB - 1) < M / 2` (`|Z| < M / 2`).
    static func truncationBits(for scheme: OzakiRNSScheme, inner: Int) -> Int {
        let logK = log2(Double(Swift.max(inner, 1)))
        let rawBits = floor((scheme.dynamicRangeBits - 1.05 - logK) * 0.5)
        let perOperand = rawBits.isFinite ? Int(Swift.max(4.0, Swift.min(26.0, rawBits))) : 4
        return Swift.min(Swift.max(perOperand, 4), 26)
    }

    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let M = shape.rows
        let N = shape.columns
        let K = shape.inner
        guard output.elementCount == M * N, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(expected: [M * N], actual: [output.elementCount])
        }
        guard M > 0, N > 0, K > 0 else { return }
        guard let m32 = Int32(exactly: M), let n32 = Int32(exactly: N), let k32 = Int32(exactly: K)
        else {
            throw EngineError.invalidShape(dimensions: [K, N, M])
        }

        let aFloats = try Self.materialise(request.input)
        let entry = try prepareWeights(request.weights, columns: N, inner: K)
        let scheme = entry.scheme
        let modCount = scheme.moduli.count
        let bits = Self.truncationBits(for: scheme, inner: K)
        let qA = Self.quantizeRows(aFloats, rows: M, cols: K, truncBits: bits)

        var aResidues = [[Int8]](
            repeating: [Int8](repeating: 0, count: M * K), count: modCount)
        for mIdx in 0 ..< modCount {
            for idx in 0 ..< (M * K) {
                aResidues[mIdx][idx] = scheme.centeredResidue(qA.integers[idx], modulusIndex: mIdx)
            }
        }

        let allPartials = try AMXWorker.shared.run { token throws(EngineError) -> [Int32] in
            var flat = [Int32](repeating: 0, count: modCount * M * N)
            var single = [Int32](repeating: 0, count: M * N)
            for mIdx in 0 ..< modCount {
                try token.multiplyInt8(
                    activations: aResidues[mIdx], panels: entry.panels[mIdx],
                    rows: m32, columns: n32, inner: k32, into: &single)
                let dstBase = mIdx * M * N
                for i in 0 ..< (M * N) { flat[dstBase + i] = single[i] }
            }
            return flat
        }

        var biasValues: [Float]?
        if let bias = request.bias { biasValues = try Self.materialise(bias) }

        let planeStride = M * N
        output.withMutableSpan(of: Float.self) { dst in
            for r in 0 ..< M {
                let rScale = qA.scales[r]
                for c in 0 ..< N {
                    let cell = r * N + c
                    let exactInt =
                        (rScale == 0 || entry.colScales[c] == 0)
                        ? 0.0
                        : scheme.reconstruct(allPartials, baseOffset: cell, stride: planeStride)
                    var val = Float(exactInt * rScale * entry.colScales[c])
                    if let biasValues { val += biasValues[c] }
                    dst[cell] = val
                }
            }
        }
    }

    private func prepareWeights(
        _ weights: TensorView, columns N: Int, inner K: Int
    ) throws(EngineError) -> CachedModulusPanels.Entry {
        let addr = unsafe weights.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }
        let key = CachedModulusPanels.Key(
            base: addr, length: weights.bytes.count, columns: N, inner: K,
            targetBits: tier.targetBits)
        if let hit = cache.store.withLock({ $0[key] }) { return hit }

        let wFloats = try Self.materialise(weights)
        let scheme = OzakiRNSScheme.solve(targetBits: tier.targetBits, inner: K)
        let bits = Self.truncationBits(for: scheme, inner: K)
        let qW = Self.quantizeRows(wFloats, rows: N, cols: K, truncBits: bits)

        var builtPanels: [PackedPanels] = []
        builtPanels.reserveCapacity(scheme.moduli.count)
        for mIdx in 0 ..< scheme.moduli.count {
            var wRes = [Int8](repeating: 0, count: N * K)
            for idx in 0 ..< (N * K) {
                wRes[idx] = scheme.centeredResidue(qW.integers[idx], modulusIndex: mIdx)
            }
            guard let panel = PackedPanels(int8Weights: wRes, columns: N, inner: K) else {
                throw EngineError.allocationTooLarge(
                    requested: Int(amx_packed_int8_b_bytes(Int32(N), Int32(K))), limit: 0)
            }
            builtPanels.append(panel)
        }
        let built = CachedModulusPanels.Entry(
            scheme: scheme, colScales: qW.scales, panels: builtPanels)
        return cache.store.withLock { store in
            if let existing = store[key] { return existing }
            store[key] = built
            return built
        }
    }

    private static func materialise(_ view: TensorView) throws(EngineError) -> [Float] {
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        return try widened.toFloat32Array()
    }

    private func outOfScope(_ what: String) -> EngineError {
        .unsupportedOperation(backend: Self.backendIdentifier.rawValue, operation: what)
    }

    public func rmsNorm(_ request: NormalisationRequest, into output: inout MutableTensor) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }
    public func softmax(_ request: SoftmaxRequest, into output: inout MutableTensor) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }
    public func rotaryEmbedding(_ request: RotaryRequest, into output: inout MutableTensor) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }
    public func activation(_ request: ActivationRequest, into output: inout MutableTensor) throws(EngineError) {
        throw outOfScope(request.descriptor.description)
    }
    public func dequantise(_ view: TensorView, into output: inout MutableTensor) throws(EngineError) {
        throw outOfScope("dequantise \(view.quantisation)")
    }
}
