import AemiRegex
import BasaltCore
import BasaltStructured
import Testing

@Suite("Frontier 2025-2026: RegexGrammar (RE#), TurboQuant+QJL, DraftTokenTree, ErrorFeedbackState")
struct FrontierAlgorithmsTests {
    @Test func `RegexGrammar enforces POPL 2025 RE# intersection and complement in GaaD`() throws {
        // Match exactly 4 digits `[0-9]{4}` EXCEPT `"0000"` using RE# intersection & complement!
        let digit = SymbolicRegex.byteSet(
            SymbolicRegex.ByteMask256(bytes: Array(UInt8(ascii: "0") ... UInt8(ascii: "9"))))
        let twoDigits = SymbolicRegex.concat(digit, digit)
        let fourDigits = SymbolicRegex.concat(twoDigits, twoDigits)
        let notZeros = SymbolicRegex.complement(.literal("0000"))
        let grammar = RegexGrammar(.intersection(fourDigits, notZeros))

        // Walk valid "2026"
        var st = grammar.initialState
        for b in Array("2026".utf8) {
            st = try #require(grammar.step(st, b))
        }
        #expect(grammar.isComplete(st))

        // Walk forbidden "0000" — must NOT be complete at end!
        var zeroSt = grammar.initialState
        for b in Array("0000".utf8) {
            guard let next = grammar.step(zeroSt, b) else {
                break
            }
            zeroSt = next
        }
        #expect(!grammar.isComplete(zeroSt))
    }

    @Test func `TurboQuant 3-bit + 1-bit QJL preserves inner products with near-zero bias on outlier keys`()
        throws
    {
        let dim = 128
        let codec = try TurboQuantCodec(dimension: dim, valueBits: 3)

        // Generate 64 key/query pairs WITH extreme 50x outlier channels (where uniform quant collapses!)
        var state: UInt64 = 0x1234_5678_9ABC_DEF0
        func nextNormal() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let u = Float(state >> 40) / Float(1 << 24)
            return (u - 0.5) * 2.0
        }

        var sumBias: Double = 0
        var sumSqErr: Double = 0
        var sumSqTrue: Double = 0
        let trials = 64
        for _ in 0 ..< trials {
            var k = (0 ..< dim).map { _ in nextNormal() }
            var q = (0 ..< dim).map { _ in nextNormal() }
            // Plant massive outlier channels (typical of Llama/Qwen/Gemma attention keys!)
            k[3] = 35.0
            k[71] = -28.0
            q[3] = 1.5
            q[71] = -1.2

            let trueDot = zip(q, k).reduce(Float(0)) { $0 + $1.0 * $1.1 }
            let packed = try codec.quantize(k)
            let estDot = try codec.innerProduct(query: q, key: packed)
            let err = Double(estDot - trueDot)
            sumBias += err
            sumSqErr += err * err
            sumSqTrue += Double(trueDot * trueDot)
        }
        let relRMSE = (sumSqErr / sumSqTrue).squareRoot()
        let meanBias = abs(sumBias / Double(trials))
        #expect(relRMSE < 0.08, "TurboQuant+QJL relRMSE too high: \(relRMSE)")
        #expect(meanBias < 2.5, "TurboQuant+QJL bias too high: \(meanBias)")

        // Theoretical 3-bit Gaussian Lloyd-Max distortion is D = 0.03454 -> expected cosine = sqrt(1 - D) ≈ 0.98258!
        let sample = (0 ..< dim).map { Float($0 % 11) - 5.0 }
        let packed = try codec.quantize(sample)
        let recon = codec.dequantize(packed)
        let cos = EmbeddingModel.cosineSimilarity(sample, recon)
        #expect(cos > 0.978, "TurboQuant 3-bit reconstruction cosine below Lloyd-Max bound: \(cos)")
    }

    @Test func `DraftTokenTree verifies exact greedy root-to-leaf path and builds ancestor mask`() {
        // Tree: root(0) -> child1(tok=10), child2(tok=20)
        //       child2(2) -> child3(tok=30), child4(tok=40)
        //       child3(3) -> child5(tok=50)
        var tree = DraftTokenTree(rootToken: 1)
        let c1 = tree.addChild(token: 10, parent: 0)
        let c2 = tree.addChild(token: 20, parent: 0)
        let c3 = tree.addChild(token: 30, parent: c2)
        let c4 = tree.addChild(token: 40, parent: c2)
        let c5 = tree.addChild(token: 50, parent: c3)
        #expect(tree.relativePositions(basePosition: 100) == [100, 101, 101, 102, 102, 103])

        let mask = tree.ancestorAttentionMask()
        #expect(mask[c5] == [true, false, true, true, false, true])
        #expect(mask[c4] == [true, false, true, false, true, false])
        #expect(mask[c1] == [true, true, false, false, false, false])

        // Target greedy predicts: root->20, c1->99, c2->30, c3->50, c4->99, c5->77 (bonus!)
        let (accepted, path) = tree.verifyGreedy(predictedNext: [20, 99, 30, 50, 99, 77])
        #expect(accepted == [20, 30, 50, 77])
        #expect(path == [0, c2, c3, c5])
    }

    @Test func `ErrorFeedbackStateQuantizer suppresses recurrent drift vs naive 8-bit quantization`()
        throws
    {
        // Simulate 40 steps of a DeltaNet recurrent state accumulator with tiny updates (0.002)
        // that fall below half an 8-bit quantization step when a large entry (1.0) is in the same row!
        let rows = 4
        let cols = 16
        var ef = try ErrorFeedbackStateQuantizer(rows: rows, columns: cols, bits: 8)
        var exact = [Float](repeating: 0, count: rows * cols)
        var naive = [Float](repeating: 0, count: rows * cols)
        var shaped = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            exact[r * cols] = 1.0
            naive[r * cols] = 1.0
            shaped[r * cols] = 1.0
        }

        let stepDelta: Float = 0.0025  // < 0.5 * (1.0 / 127) = 0.00393 -> naive 8-bit rounds to ZERO every step!
        for _ in 0 ..< 40 {
            for i in 0 ..< exact.count where i % cols != 0 {
                exact[i] += stepDelta
                naive[i] += stepDelta
                shaped[i] += stepDelta
            }
            // Naive quantization (fresh quantizer with zero feedback)
            var stateless = try ErrorFeedbackStateQuantizer(rows: rows, columns: cols, bits: 8)
            naive = try stateless.dequantize(try stateless.quantize(naive))
            // Error-feedback quantization (retains residual error across steps!)
            shaped = try ef.dequantize(try ef.quantize(shaped))
        }

        // After 40 steps, exact non-anchor entries reached 0.10; naive stayed stuck at 0.00, while error-feedback tracked ~0.10!
        var naiveErr: Float = 0
        var shapedErr: Float = 0
        for i in 0 ..< exact.count where i % cols != 0 {
            naiveErr = Swift.max(naiveErr, abs(naive[i] - exact[i]))
            shapedErr = Swift.max(shapedErr, abs(shaped[i] - exact[i]))
        }
        #expect(naiveErr > 0.09, "Expected naive 8-bit to stall on sub-LSB updates")
        #expect(shapedErr < 0.008, "Error-feedback should track sub-LSB recurrent updates (got \(shapedErr))")
    }
}
