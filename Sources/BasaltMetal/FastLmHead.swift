import AemiKernel
public import BasaltCore
import Foundation
import Metal

/// Two-stage zero-calibration vocabulary head accelerator (`FastLmHead.metal`):
/// - **Stage 1 (Coarse Screen):** Projects the hidden state onto a compact 1-byte/element INT8 sketch of the
///   highest-energy weight columns across all `vocabSize` rows, computing both an approximate logit and a
///   mathematically sound Cauchy-Schwarz upper bound per row.
/// - **Stage 2 (Exact Verification):** Evaluates exact FP32 dot products ONLY on the top-`K` surviving candidate
///   rows (plus any unverified rows whose upper bound exceeds `bestExact` when `exactFallback == true`),
///   guaranteeing exact greedy `argmax` parity with full `lm_head` while eliminating >95% of vocab bandwidth.
public final class FastLmHead: Sendable {
    /// Result of one `FastLmHead` greedy or top-K evaluation.
    public struct Result: Sendable, Equatable {
        public let tokenID: Int
        public let logit: Float
        public let evaluatedCandidates: Int
        public let usedExactFallback: Bool
    }

    private struct ScreenParams {
        var vocabSize: UInt32
        var sketchDim: UInt32
        var xSubNorm: Float
        var xRemNorm: Float
    }

    private struct VerifyParams {
        var columns: UInt32
        var candidateCount: UInt32
        var rowStride: UInt32
        var weightOffset: UInt32
        var unitsPerRow: UInt32
    }

    /// SAFETY: read-only buffers allocated once at init; scratch buffers are mutated exclusively under `scratchLock`.
    private struct Buffers: @unchecked Sendable {
        let weightsBox: MetalBufferBox
        var weights: any MTLBuffer { weightsBox.buffer }
        let sketch: any MTLBuffer
        let rowScales: any MTLBuffer
        let subErrNorms: any MTLBuffer
        let remNorms: any MTLBuffer
        let xFull: any MTLBuffer
        let xSub: any MTLBuffer
        let approxOut: any MTLBuffer
        let upperOut: any MTLBuffer
        let candidateIDs: any MTLBuffer
        let logitsOut: any MTLBuffer
    }

    public let vocabSize: Int
    public let hiddenDimension: Int
    public let sketchDimension: Int
    public let candidateCount: Int
    public let quantisation: QuantisationScheme

    private let context: MetalContext
    private let verifyKernel: MetalKernel
    private let rowStride: Int
    private let weightOffset: Int
    private let unitsPerRow: Int
    private let topColumns: [Int]
    private let remainderMask: [Bool]
    private let buffers: Buffers
    private let scratchLock = Lock<Void>(())

    /// Builds a zero-calibration `FastLmHead` directly from `weights` (`[hiddenDimension, vocabSize]`).
    /// Supports `.none(.float32)`, `.none(.float16)`, `.q4_0`, `.q8_0`, `.q4_K`, and `.q6_K`.
    public init(
        weights: TensorView,
        on backend: MetalBackend,
        candidateCount: Int = 256,
        sketchDimension: Int = 64
    ) throws(EngineError) {
        guard weights.shape.rank == 2 else {
            throw EngineError.invalidShape(dimensions: weights.shape.dimensions)
        }
        let dim = weights.shape.dimensions[0]
        let vocab = weights.shape.dimensions[1]
        guard dim > 0, vocab > 0, candidateCount > 0, sketchDimension > 0 else {
            throw EngineError.invalidShape(dimensions: [dim, vocab, candidateCount, sketchDimension])
        }
        let (verifyKernel, rowStride, unitsPerRow) = try Self.resolveVerifyKernel(
            scheme: weights.descriptor.quantisation, columns: dim)
        let sDim = Swift.min(dim, sketchDimension)
        let kCount = Swift.min(vocab, candidateCount)

        // Stream in 1024-row chunks (<16 MB peak host RAM instead of >4 GB for 248K x 4096 vocabularies).
        let (topCols, remMask) = try Self.selectTopEnergyColumnsChunked(
            weights, vocab: vocab, dim: dim, count: sDim)
        let sketchData = try Self.buildSketchChunked(
            weights, vocab: vocab, dim: dim, topCols: topCols, remMask: remMask)

        let ctx = backend.context
        var wrappedWeight: (box: MetalBufferBox, offset: Int)?
        _ = ctx.withDeviceBuffer(weights.bytes) { buffer, offset in
            wrappedWeight = (MetalBufferBox(buffer, backing: weights), offset)
        }
        let weightBox: MetalBufferBox
        let resolvedWeightOffset: Int
        if let wrappedWeight {
            weightBox = wrappedWeight.box
            resolvedWeightOffset = wrappedWeight.offset
        } else if let copied = ctx.makeBuffer(bytes: weights.bytes) {
            weightBox = MetalBufferBox(copied)
            resolvedWeightOffset = 0
        } else {
            throw EngineError.allocationTooLarge(requested: weights.bytes.count, limit: ctx.allocationBytes)
        }
        guard let sketchBuf = ctx.makeBuffer(array: sketchData.sketch),
            let scaleBuf = ctx.makeBuffer(array: sketchData.scales),
            let subErrBuf = ctx.makeBuffer(array: sketchData.subErrNorms),
            let remNormBuf = ctx.makeBuffer(array: sketchData.remNorms),
            let xFullBuf = ctx.device.makeBuffer(
                length: dim * MemoryLayout<Float>.stride, options: .storageModeShared),
            let xSubBuf = ctx.device.makeBuffer(
                length: sDim * MemoryLayout<Float>.stride, options: .storageModeShared),
            let approxBuf = ctx.device.makeBuffer(
                length: vocab * MemoryLayout<Float>.stride, options: .storageModeShared),
            let upperBuf = ctx.device.makeBuffer(
                length: vocab * MemoryLayout<Float>.stride, options: .storageModeShared),
            let candBuf = ctx.device.makeBuffer(
                length: vocab * MemoryLayout<UInt32>.stride, options: .storageModeShared),
            let logitsBuf = ctx.device.makeBuffer(
                length: vocab * MemoryLayout<Float>.stride, options: .storageModeShared)
        else {
            throw EngineError.allocationTooLarge(requested: weights.bytes.count, limit: ctx.allocationBytes)
        }

        self.vocabSize = vocab
        self.hiddenDimension = dim
        self.sketchDimension = sDim
        self.candidateCount = kCount
        self.quantisation = weights.descriptor.quantisation
        self.context = ctx
        self.verifyKernel = verifyKernel
        self.rowStride = rowStride
        self.weightOffset = resolvedWeightOffset
        self.unitsPerRow = unitsPerRow
        self.topColumns = topCols
        self.remainderMask = remMask
        self.buffers = Buffers(
            weightsBox: weightBox, sketch: sketchBuf, rowScales: scaleBuf,
            subErrNorms: subErrBuf, remNorms: remNormBuf, xFull: xFullBuf,
            xSub: xSubBuf, approxOut: approxBuf, upperOut: upperBuf,
            candidateIDs: candBuf, logitsOut: logitsBuf)
    }

    /// Evaluates greedy `argmax` for hidden state `hidden` (`count == hiddenDimension`).
    /// When `exactFallback` is `true`, verifies any unscreened row whose Cauchy-Schwarz upper bound exceeds
    /// the Stage-2 winner, guaranteeing 100% exact greedy parity with full `lm_head`.
    public func selectArgMax(
        hidden: [Float],
        exactFallback: Bool = true
    ) throws(EngineError) -> Result {
        guard hidden.count == hiddenDimension else {
            throw EngineError.shapeMismatch(expected: [hiddenDimension], actual: [hidden.count])
        }
        return try scratchLock.withLock { (_) throws(EngineError) in
            let (xSubNorm, xRemNorm) = stageHidden(hidden)
            try dispatchScreen(xSubNorm: xSubNorm, xRemNorm: xRemNorm)

            let approxPtr = unsafe buffers.approxOut.contents().assumingMemoryBound(to: Float.self)
            let upperPtr = unsafe buffers.upperOut.contents().assumingMemoryBound(to: Float.self)
            let initialIDs = unsafe Self.selectTopK(approxPtr, count: vocabSize, k: candidateCount)

            try dispatchVerify(candidateIDs: initialIDs)
            let logitsPtr = unsafe buffers.logitsOut.contents().assumingMemoryBound(to: Float.self)
            var bestToken = Int(initialIDs[0])
            var bestLogit = unsafe logitsPtr[0]
            for i in 1 ..< initialIDs.count {
                let v = unsafe logitsPtr[i]
                let tok = Int(initialIDs[i])
                if (bestLogit.isNaN && !v.isNaN) || v > bestLogit || (v == bestLogit && tok < bestToken) {
                    bestLogit = v
                    bestToken = tok
                }
            }
            var evaluated = initialIDs.count
            var didFallback = false

            if exactFallback, candidateCount < vocabSize {
                var verified = [Bool](repeating: false, count: vocabSize)
                for id in initialIDs { verified[Int(id)] = true }
                var survivors: [UInt32] = []
                for r in 0 ..< vocabSize where !verified[r] {
                    let u = unsafe upperPtr[r]
                    if Self.shouldVerifyCandidate(upperBound: u, bestLogit: bestLogit) {
                        survivors.append(UInt32(r))
                    }
                }
                if !survivors.isEmpty {
                    didFallback = true
                    try dispatchVerify(candidateIDs: survivors)
                    evaluated += survivors.count
                    for i in 0 ..< survivors.count {
                        let v = unsafe logitsPtr[i]
                        let tok = Int(survivors[i])
                        if (bestLogit.isNaN && !v.isNaN) || v > bestLogit || (v == bestLogit && tok < bestToken) {
                            bestLogit = v
                            bestToken = tok
                        }
                    }
                }
            }
            return Result(
                tokenID: bestToken,
                logit: bestLogit,
                evaluatedCandidates: evaluated,
                usedExactFallback: didFallback)
        }
    }

    /// Returns `true` when an unscreened vocabulary row must be exactly verified against `bestLogit`.
    /// Uses negated `<` (`!(upperBound < bestLogit - tolerance)`) so `NaN` upper bounds or a `NaN`
    /// `bestLogit` ALWAYS fall back to exact verification instead of being silently skipped.
    internal static func shouldVerifyCandidate(
        upperBound: Float, bestLogit: Float, tolerance: Float = 1e-4
    ) -> Bool {
        !(upperBound < bestLogit - tolerance)
    }

    private func stageHidden(_ hidden: [Float]) -> (xSubNorm: Float, xRemNorm: Float) {
        let fullDst = unsafe buffers.xFull.contents().assumingMemoryBound(to: Float.self)
        let subDst = unsafe buffers.xSub.contents().assumingMemoryBound(to: Float.self)
        for i in 0 ..< hiddenDimension { unsafe fullDst[i] = hidden[i] }
        var subSq: Float = 0
        for j in 0 ..< sketchDimension {
            let v = hidden[topColumns[j]]
            unsafe subDst[j] = v
            subSq += v * v
        }
        var remSq: Float = 0
        for i in 0 ..< hiddenDimension where remainderMask[i] {
            let v = hidden[i]
            remSq += v * v
        }
        return (subSq.squareRoot(), remSq.squareRoot())
    }

    private func dispatchScreen(xSubNorm: Float, xRemNorm: Float) throws(EngineError) {
        guard let cb = context.queue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            throw EngineError.unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue, operation: "fast_lmhead_screen")
        }
        var params = ScreenParams(
            vocabSize: UInt32(vocabSize),
            sketchDim: UInt32(sketchDimension),
            xSubNorm: xSubNorm,
            xRemNorm: xRemNorm)
        enc.setComputePipelineState(context.pipeline(.fastLmHeadScreen))
        enc.setBuffer(buffers.sketch, offset: 0, index: 0)
        enc.setBuffer(buffers.rowScales, offset: 0, index: 1)
        enc.setBuffer(buffers.subErrNorms, offset: 0, index: 2)
        enc.setBuffer(buffers.remNorms, offset: 0, index: 3)
        enc.setBuffer(buffers.xSub, offset: 0, index: 4)
        enc.setBuffer(buffers.approxOut, offset: 0, index: 5)
        enc.setBuffer(buffers.upperOut, offset: 0, index: 6)
        unsafe enc.setBytes(&params, length: MemoryLayout<ScreenParams>.stride, index: 7)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let grid = MTLSize(width: vocabSize.dividedRoundingUp(by: 256), height: 1, depth: 1)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    private func dispatchVerify(candidateIDs: [UInt32]) throws(EngineError) {
        guard !candidateIDs.isEmpty else { return }
        let idDst = unsafe buffers.candidateIDs.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0 ..< candidateIDs.count { unsafe idDst[i] = candidateIDs[i] }
        guard let cb = context.queue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            throw EngineError.unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue, operation: verifyKernel.rawValue)
        }
        var params = VerifyParams(
            columns: UInt32(hiddenDimension),
            candidateCount: UInt32(candidateIDs.count),
            rowStride: UInt32(rowStride),
            weightOffset: UInt32(weightOffset),
            unitsPerRow: UInt32(unitsPerRow))
        enc.setComputePipelineState(context.pipeline(verifyKernel))
        enc.setBuffer(buffers.weights, offset: 0, index: 0)
        enc.setBuffer(buffers.xFull, offset: 0, index: 1)
        enc.setBuffer(buffers.candidateIDs, offset: 0, index: 2)
        enc.setBuffer(buffers.logitsOut, offset: 0, index: 3)
        unsafe enc.setBytes(&params, length: MemoryLayout<VerifyParams>.stride, index: 4)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let grid = MTLSize(width: candidateIDs.count.dividedRoundingUp(by: 8), height: 1, depth: 1)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}

extension FastLmHead {
    private static func resolveVerifyKernel(
        scheme: QuantisationScheme, columns: Int
    ) throws(EngineError) -> (MetalKernel, Int, Int) {
        switch scheme {
            case .none(.float32):
                return (.fastLmHeadVerifyFloat32, columns * 4, 0)
            case .none(.float16):
                return (.fastLmHeadVerifyFloat16, columns * 2, 0)
            case .q4_0:
                let stride = try MetalBackend.rowStride(of: scheme, inner: columns)
                return (.fastLmHeadVerifyQ4_0, stride, MetalPacking.of(scheme)?.unitCount(forElements: columns) ?? 0)
            case .q8_0:
                let stride = try MetalBackend.rowStride(of: scheme, inner: columns)
                return (.fastLmHeadVerifyQ8_0, stride, MetalPacking.of(scheme)?.unitCount(forElements: columns) ?? 0)
            case .q4_K:
                let stride = try MetalBackend.rowStride(of: scheme, inner: columns)
                return (.fastLmHeadVerifyQ4_K, stride, MetalPacking.of(scheme)?.unitCount(forElements: columns) ?? 0)
            case .q6_K:
                let stride = try MetalBackend.rowStride(of: scheme, inner: columns)
                return (.fastLmHeadVerifyQ6_K, stride, MetalPacking.of(scheme)?.unitCount(forElements: columns) ?? 0)
            default:
                throw EngineError.unsupportedQuantisation("FastLmHead does not support \(scheme)")
        }
    }

    private static let initChunkRows = 1024

    private static func selectTopEnergyColumnsChunked(
        _ weights: TensorView, vocab: Int, dim: Int, count: Int
    ) throws(EngineError) -> (topCols: [Int], remainderMask: [Bool]) {
        var colEnergy = [Float](repeating: 0, count: dim)
        let rowStep = Swift.max(1, vocab / 2048)
        let sampleChunk = Swift.min(initChunkRows, vocab)
        var r0 = 0
        while r0 < vocab {
            let r1 = Swift.min(vocab, r0 + sampleChunk)
            let slice = try weights.rows(r0 ..< r1)
            var f32 = MutableTensor(dataType: .float32, shape: slice.shape)
            try BlockDequantiser.dequantise(slice, into: &f32)
            let floats = try f32.toFloat32Array()
            let localRows = r1 - r0
            var r = 0
            while r < localRows {
                let base = r * dim
                for c in 0 ..< dim {
                    let v = floats[base + c]
                    colEnergy[c] += v * v
                }
                r += rowStep
            }
            r0 = r1
        }
        let ranked = (0 ..< dim).sorted { colEnergy[$0] > colEnergy[$1] }
        let topCols = Array(ranked.prefix(count))
        var remMask = [Bool](repeating: true, count: dim)
        for c in topCols { remMask[c] = false }
        return (topCols, remMask)
    }

    private struct SketchPayload {
        let sketch: [Int8]
        let scales: [Float]
        let subErrNorms: [Float]
        let remNorms: [Float]
    }

    private static func buildSketchChunked(
        _ weights: TensorView, vocab: Int, dim: Int, topCols: [Int], remMask: [Bool]
    ) throws(EngineError) -> SketchPayload {
        let sDim = topCols.count
        var sketch = [Int8](repeating: 0, count: vocab * sDim)
        var scales = [Float](repeating: 0, count: vocab)
        var subErrNorms = [Float](repeating: 0, count: vocab)
        var remNorms = [Float](repeating: 0, count: vocab)
        var r0 = 0
        while r0 < vocab {
            let r1 = Swift.min(vocab, r0 + initChunkRows)
            let slice = try weights.rows(r0 ..< r1)
            var f32 = MutableTensor(dataType: .float32, shape: slice.shape)
            try BlockDequantiser.dequantise(slice, into: &f32)
            let floats = try f32.toFloat32Array()
            let localRows = r1 - r0
            for localR in 0 ..< localRows {
                let r = r0 + localR
                let base = localR * dim
                var maxAbs: Float = 0
                for j in 0 ..< sDim {
                    let a = abs(floats[base + topCols[j]])
                    if a > maxAbs { maxAbs = a }
                }
                let scale = maxAbs > 0 ? (maxAbs / 127.0) : 0
                let invScale = scale > 0 ? (1.0 / scale) : 0
                scales[r] = scale
                var errSq: Float = 0
                for j in 0 ..< sDim {
                    let w = floats[base + topCols[j]]
                    let scaled = (w * invScale).rounded()
                    let qInt = scaled.isFinite ? Int(Swift.max(-127.0, Swift.min(127.0, scaled))) : 0
                    let q = Int8(Swift.max(-127, Swift.min(127, qInt)))
                    sketch[r * sDim + j] = q
                    let diff = w - Float(q) * scale
                    errSq += diff * diff
                }
                subErrNorms[r] = errSq.squareRoot()
                var remSq: Float = 0
                for c in 0 ..< dim where remMask[c] {
                    let w = floats[base + c]
                    remSq += w * w
                }
                remNorms[r] = remSq.squareRoot()
            }
            r0 = r1
        }
        return SketchPayload(
            sketch: sketch, scales: scales, subErrNorms: subErrNorms, remNorms: remNorms)
    }

    /// Selects the top-`k` indices by descending approximate score using a bounded min-heap (`O(V log K)`).
    private static func selectTopK(
        _ scores: UnsafePointer<Float>, count: Int, k: Int
    ) -> [UInt32] {
        guard k < count else { return (0 ..< count).map(UInt32.init) }
        var heapIdx = [UInt32](repeating: 0, count: k)
        var heapVal = [Float](repeating: -.infinity, count: k)
        var size = 0
        for r in 0 ..< count {
            let v = unsafe scores[r]
            if size < k {
                heapIdx[size] = UInt32(r)
                heapVal[size] = v
                var pos = size
                size += 1
                while pos > 0 {
                    let parent = (pos - 1) >> 1
                    if heapVal[parent] <= heapVal[pos] { break }
                    heapVal.swapAt(parent, pos)
                    heapIdx.swapAt(parent, pos)
                    pos = parent
                }
            } else if v > heapVal[0] {
                heapVal[0] = v
                heapIdx[0] = UInt32(r)
                var pos = 0
                while true {
                    let left = (pos << 1) + 1
                    let right = left + 1
                    var smallest = pos
                    if left < k, heapVal[left] < heapVal[smallest] { smallest = left }
                    if right < k, heapVal[right] < heapVal[smallest] { smallest = right }
                    if smallest == pos { break }
                    heapVal.swapAt(pos, smallest)
                    heapIdx.swapAt(pos, smallest)
                    pos = smallest
                }
            }
        }
        return heapIdx
    }
}

extension MetalContext {
    fileprivate func makeBuffer(bytes: Data) -> (any MTLBuffer)? {
        guard !bytes.isEmpty else { return nil }
        return unsafe bytes.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return nil }
            return unsafe device.makeBuffer(bytes: ptr, length: bytes.count, options: .storageModeShared)
        }
    }

    fileprivate func makeBuffer<T>(array: [T]) -> (any MTLBuffer)? {
        guard !array.isEmpty else { return nil }
        return array.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return nil }
            return unsafe device.makeBuffer(
                bytes: ptr, length: array.count * MemoryLayout<T>.stride, options: .storageModeShared)
        }
    }
}
