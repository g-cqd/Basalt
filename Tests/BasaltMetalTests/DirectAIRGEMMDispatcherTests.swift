#if canImport(Metal) && os(macOS)
    import BasaltMetal
    import BasaltSilicon
    import Foundation
    import Metal
    import Testing

    @Suite("BasaltMetal DirectAIRGEMMDispatcher & AGX3 RevCD Device Memory Tests", .serialized)
    struct DirectAIRGEMMDispatcherTests {
        @Test("AGX3 RevC (M5) & RevD (M6) device load/store decode and round-trip byte-identically")
        func testRevCDDeviceLoadStore() throws {
            let revC: [(UInt8, Bool, [UInt8])] = [
                (1, false, [0x0F, 0x00, 0x03, 0x02, 0x18, 0x22, 0x10, 0xC0]),
                (4, false, [0x0F, 0x00, 0x03, 0x08, 0x78, 0x2A, 0x10, 0x80]),
                (1, true, [0x0F, 0x04, 0x03, 0x02, 0x01, 0x06, 0x10, 0xC0]),
                (4, true, [0x0F, 0x04, 0x03, 0x08, 0x61, 0x0E, 0x10, 0x80])
            ]
            for (words, isStore, bytes) in revC {
                let decoded = try #require(AGX3Instruction.decode(bytes, at: 0, revision: .agx3RevC))
                #expect(decoded.1 == 8)
                if isStore {
                    guard case .deviceStoreRevC(let w, _) = decoded.0 else {
                        Issue.record("expected deviceStoreRevC")
                        continue
                    }
                    #expect(w == words)
                } else {
                    guard case .deviceLoadRevC(let w, _) = decoded.0 else {
                        Issue.record("expected deviceLoadRevC")
                        continue
                    }
                    #expect(w == words)
                }
                #expect(decoded.0.encode() == bytes)
            }

            let revD: [(UInt8, Bool, [UInt8])] = [
                (1, false, [0x29, 0x01, 0x00, 0x03, 0x24, 0x08, 0x80, 0x00, 0x01, 0x00]),
                (4, false, [0x29, 0x01, 0x00, 0x09, 0x04, 0x08, 0x80, 0x70, 0x01, 0x00]),
                (1, true, [0xA9, 0x01, 0x04, 0x03, 0x21, 0x28, 0x00, 0x00, 0x01, 0x00]),
                (4, true, [0xA9, 0x01, 0x04, 0x09, 0x01, 0x28, 0x00, 0x70, 0x01, 0x00])
            ]
            for (words, isStore, bytes) in revD {
                let decoded = try #require(AGX3Instruction.decode(bytes, at: 0, revision: .agx3RevD))
                #expect(decoded.1 == 10)
                if isStore {
                    guard case .deviceStoreRevD(let w, _) = decoded.0 else {
                        Issue.record("expected deviceStoreRevD")
                        continue
                    }
                    #expect(w == words)
                } else {
                    guard case .deviceLoadRevD(let w, _) = decoded.0 else {
                        Issue.record("expected deviceLoadRevD")
                        continue
                    }
                    #expect(w == words)
                }
                #expect(decoded.0.encode() == bytes)
            }
        }

        @Test("LIVE GPU: DirectAIRGEMMDispatcher 64x64 GEMM + in-register column bias-add + ReLU")
        func testLiveDirectAIRGEMMWithBias() throws {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
            let dispatcher = DirectAIRGEMMDispatcher(device: device)
            let shape = DirectAIRGEMMDispatcher.MatrixShape(m: 64, n: 64, k: 64)

            let aF16: [Float16] = (0 ..< (shape.m * shape.k)).map { Float16(Float(($0 * 5 + 1) % 11 - 5) * 0.125) }
            let bF16: [Float16] = (0 ..< (shape.k * shape.n)).map { Float16(Float(($0 * 7 + 3) % 13 - 6) * 0.125) }
            let bias: [Float] = (0 ..< shape.n).map { Float($0 % 9 - 4) * 0.5 }

            let aBuf = try #require(
                unsafe device.makeBuffer(bytes: aF16, length: aF16.count * 2, options: .storageModeShared)
            )
            let bBuf = try #require(
                unsafe device.makeBuffer(bytes: bF16, length: bF16.count * 2, options: .storageModeShared)
            )
            let biasBuf = try #require(
                unsafe device.makeBuffer(bytes: bias, length: bias.count * 4, options: .storageModeShared)
            )
            let cBuf = try #require(device.makeBuffer(length: shape.m * shape.n * 4, options: .storageModeShared))

            let cb = try #require(queue.makeCommandBuffer())
            let enc = try #require(cb.makeComputeCommandEncoder())
            do {
                try dispatcher.encodeBlocked64x64WithBias(
                    into: enc,
                    buffers: .init(a: aBuf, b: bBuf, bias: biasBuf, c: cBuf),
                    shape: shape,
                    epilogue: .relu
                )
            } catch {
                enc.endEncoding()
                throw error
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let out = unsafe Array(
                UnsafeBufferPointer(
                    start: cBuf.contents().assumingMemoryBound(to: Float.self),
                    count: shape.m * shape.n
                )
            )
            var maxDiff: Double = 0
            for r in 0 ..< shape.m {
                for c in 0 ..< shape.n {
                    var acc = Double(bias[c])
                    for kk in 0 ..< shape.k {
                        acc += Double(aF16[r * shape.k + kk]) * Double(bF16[kk * shape.n + c])
                    }
                    maxDiff = max(maxDiff, abs(Double(out[r * shape.n + c]) - max(0.0, acc)))
                }
            }
            #expect(maxDiff < 1e-3, "DirectAIRGEMMDispatcher bias+ReLU maxDiff=\(maxDiff)")
        }

        @Test("LIVE GPU: DirectAIRGEMMDispatcher Group-wise Asymmetric W4A16 (G=32) + SiLU")
        func testLiveDirectAIRW4A16() throws {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
            let dispatcher = DirectAIRGEMMDispatcher(device: device)
            let shape = DirectAIRGEMMDispatcher.MatrixShape(m: 64, n: 64, k: 64)
            let groupSize = 32
            let numGroups = shape.k / groupSize
            let aF16: [Float16] = (0 ..< (shape.m * shape.k)).map { Float16(Float(($0 * 3 + 1) % 9 - 4) * 0.125) }
            let scalesF16: [Float16] = (0 ..< (numGroups * shape.n)).map { Float16(0.0625 + Float($0 % 5) * 0.03125) }
            let zerosF16: [Float16] = (0 ..< (numGroups * shape.n)).map { Float16(Float(7 + ($0 % 3))) }
            var bPacked = [UInt8](repeating: 0, count: shape.k * (shape.n / 2))
            var bDeq = [Double](repeating: 0, count: shape.k * shape.n)
            for row in 0 ..< shape.k {
                let g = row / groupSize
                for cp in 0 ..< (shape.n / 2) {
                    let lo = UInt8((row * 5 + cp * 3 + 2) % 16)
                    let hi = UInt8((row * 7 + cp + 4) % 16)
                    bPacked[row * (shape.n / 2) + cp] = lo | (hi << 4)
                    bDeq[row * shape.n + cp * 2] =
                        (Double(lo) - Double(zerosF16[g * shape.n + cp * 2])) * Double(scalesF16[g * shape.n + cp * 2])
                    bDeq[row * shape.n + cp * 2 + 1] =
                        (Double(hi) - Double(zerosF16[g * shape.n + cp * 2 + 1]))
                        * Double(scalesF16[g * shape.n + cp * 2 + 1])
                }
            }

            let aBuf = try #require(
                unsafe device.makeBuffer(bytes: aF16, length: aF16.count * 2, options: .storageModeShared)
            )
            let bBuf = try #require(
                unsafe device.makeBuffer(bytes: bPacked, length: bPacked.count, options: .storageModeShared)
            )
            let sBuf = try #require(
                unsafe device.makeBuffer(bytes: scalesF16, length: scalesF16.count * 2, options: .storageModeShared)
            )
            let zBuf = try #require(
                unsafe device.makeBuffer(bytes: zerosF16, length: zerosF16.count * 2, options: .storageModeShared)
            )
            let cBuf = try #require(device.makeBuffer(length: shape.m * shape.n * 4, options: .storageModeShared))
            let weights = DirectAIRGEMMDispatcher.W4A16Weights(
                packedQ4: bBuf,
                scales: sBuf,
                zeros: zBuf,
                groupSize: groupSize
            )

            let cb = try #require(queue.makeCommandBuffer())
            let enc = try #require(cb.makeComputeCommandEncoder())
            do {
                try dispatcher.encodeGroupwiseW4A16_64x64(
                    into: enc,
                    a: aBuf,
                    weights: weights,
                    c: cBuf,
                    shape: shape,
                    epilogue: .silu
                )
            } catch {
                enc.endEncoding()
                throw error
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let cOut = unsafe Array(
                UnsafeBufferPointer(
                    start: cBuf.contents().assumingMemoryBound(to: Float.self),
                    count: shape.m * shape.n
                )
            )
            var maxW4Diff: Double = 0
            for r in 0 ..< shape.m {
                for c in 0 ..< shape.n {
                    var acc = 0.0
                    for kk in 0 ..< shape.k { acc += Double(aF16[r * shape.k + kk]) * bDeq[kk * shape.n + c] }
                    let expected = acc / (1.0 + exp(-acc))
                    maxW4Diff = max(maxW4Diff, abs(Double(cOut[r * shape.n + c]) - expected))
                }
            }
            #expect(maxW4Diff < 1e-2, "Groupwise W4A16+SiLU maxDiff=\(maxW4Diff)")
        }

        @Test("LIVE GPU: DirectAIRGEMMDispatcher Causal Online-Softmax FlashAttention")
        func testLiveDirectAIRFlashAttention() throws {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
            let dispatcher = DirectAIRGEMMDispatcher(device: device)
            let seqLen = 32
            let headDim = 32
            let scale = Float(1.0 / sqrt(Double(headDim)))
            let q = (0 ..< (seqLen * headDim)).map { Float(($0 * 11 + 3) % 17 - 8) * 0.1 }
            let kMat = (0 ..< (seqLen * headDim)).map { Float(($0 * 7 + 5) % 15 - 7) * 0.1 }
            let v = (0 ..< (seqLen * headDim)).map { Float(($0 * 13 + 1) % 19 - 9) * 0.1 }
            let qBuf = try #require(
                unsafe device.makeBuffer(bytes: q, length: q.count * 4, options: .storageModeShared))
            let kBuf = try #require(
                unsafe device.makeBuffer(bytes: kMat, length: kMat.count * 4, options: .storageModeShared)
            )
            let vBuf = try #require(
                unsafe device.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared))
            let oBuf = try #require(device.makeBuffer(length: q.count * 4, options: .storageModeShared))

            let cb = try #require(queue.makeCommandBuffer())
            let enc = try #require(cb.makeComputeCommandEncoder())
            do {
                try dispatcher.encodeFlashAttention(
                    into: enc,
                    q: qBuf,
                    k: kBuf,
                    v: vBuf,
                    o: oBuf,
                    spec: .init(seqLen: seqLen, scale: scale, causal: true)
                )
            } catch {
                enc.endEncoding()
                throw error
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let oOut = unsafe Array(
                UnsafeBufferPointer(
                    start: oBuf.contents().assumingMemoryBound(to: Float.self),
                    count: seqLen * headDim
                )
            )
            var maxAttnDiff: Double = 0
            for qi in 0 ..< seqLen {
                let limit = qi + 1
                var scores = [Double](repeating: 0, count: limit)
                var maxS = -Double.infinity
                for ki in 0 ..< limit {
                    var dot = 0.0
                    for d in 0 ..< headDim { dot += Double(q[qi * headDim + d]) * Double(kMat[ki * headDim + d]) }
                    scores[ki] = dot * Double(scale)
                    maxS = max(maxS, scores[ki])
                }
                let weights = scores.map { exp($0 - maxS) }
                let sumExp = weights.reduce(0.0, +)
                for d in 0 ..< headDim {
                    var expected = 0.0
                    for ki in 0 ..< limit { expected += (weights[ki] / sumExp) * Double(v[ki * headDim + d]) }
                    maxAttnDiff = max(maxAttnDiff, abs(Double(oOut[qi * headDim + d]) - expected))
                }
            }
            #expect(maxAttnDiff < 1e-4, "DirectAIR FlashAttention maxDiff=\(maxAttnDiff)")
        }
    }
#endif
