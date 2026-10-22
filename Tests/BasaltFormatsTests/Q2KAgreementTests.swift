import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// The `Q2_K` decoder, against the same weights read through a decoder that is
/// already trusted.
///
/// **Why not golden vectors, and why not `bench.py verify`.** Neither is
/// available for this packing. A text comparison cannot gate it: TinyLlama's
/// SentencePiece splits this project's prompt into 892 pieces where llama.cpp
/// makes 889, so the same file at `Q4_K_M` already diverges as text for a
/// reason entirely about tokenisation. Pinned identifiers cannot gate it
/// either — `reference_tokens.py` refuses to emit them here, because
/// re-tokenising llama.cpp's completion yields 26 identifiers where llama.cpp
/// reports 23 decode steps, and the tool is right to refuse. And a golden
/// vector computed from the same specification this decoder was written from
/// checks only that one reading was transcribed twice.
///
/// **So the oracle is the other quantisation of the same checkpoint.**
/// `TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf` and
/// `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` are the same trained weights rounded
/// two different ways, and the decoders that read the second are pinned against
/// `ggml` elsewhere and decode token-identically to llama.cpp. Two roundings of
/// one tensor must agree closely — not exactly, since `Q2_K` carries four
/// levels a sub-block against sixteen.
///
/// **Only the tensors that are actually `Q2_K` are compared, and that is the
/// point.** A `Q2_K_M` file is a mix: it keeps `ffn_down` and `attn_v` at
/// higher precision and spends two bits only on the projections that tolerate
/// it. An earlier version of this suite compared five tensors of which four
/// were `Q4_K`/`Q6_K` in *both* files — they agreed to 0.986 whatever this
/// decoder did, and would have reported a green suite for a decoder that was
/// never called. So the scheme is read per tensor, non-`Q2_K` tensors are
/// skipped, and the count of genuinely compared tensors is asserted to be
/// non-zero.
///
/// **The threshold is set from a measured failure, not from taste.** `Q2_K`'s
/// walk order is the whole risk: two 128-weight halves, four two-bit shifts
/// each, two runs of sixteen per shift, sixteen scale bytes consumed in that
/// exact order. Any transposition still fills every output slot with a
/// well-formed number from the right block — it passes a shape check, a
/// finiteness check and a range check, and it produces fluent wrong text.
/// Transposing the two runs was measured: `blk.0.attn_q.weight` fell from
/// **0.938 to 0.108**. The floor below sits between those with margin at both
/// ends.
@Suite("Q2_K agreement")
struct Q2KAgreementTests {
    static let lowBit = ModelFixtures.directory
        .appendingPathComponent("TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf")
    static let reference = ModelFixtures.directory
        .appendingPathComponent("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

    private func floats(_ weights: ModelWeights, _ name: String) throws -> [Float] {
        let view = try weights.view(of: name)
        var output = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &output)
        return try output.toFloat32Array()
    }

    /// Pearson correlation in Double, which is what a permuted walk destroys.
    private func correlation(_ first: [Float], _ second: [Float]) -> Double {
        let count = Double(first.count)
        var sumFirst = 0.0
        var sumSecond = 0.0
        for index in first.indices {
            sumFirst += Double(first[index])
            sumSecond += Double(second[index])
        }
        let meanFirst = sumFirst / count
        let meanSecond = sumSecond / count
        var covariance = 0.0
        var varianceFirst = 0.0
        var varianceSecond = 0.0
        for index in first.indices {
            let a = Double(first[index]) - meanFirst
            let b = Double(second[index]) - meanSecond
            covariance += a * b
            varianceFirst += a * a
            varianceSecond += b * b
        }
        guard varianceFirst > 0, varianceSecond > 0 else { return 0 }
        return covariance / (varianceFirst * varianceSecond).squareRoot()
    }

    @Test func `Q2_K decodes the same weights the trusted decoder decodes`() throws {
        let lowBitURL = try ModelFixtures.require(
            Self.lowBit, "TinyLlama at Q2_K, the checkpoint this decoder was written for")
        let referenceURL = try ModelFixtures.require(
            Self.reference, "TinyLlama at Q4_K_M, the trusted reading of the same weights")
        let lowBit = try GGUFFormat.load(at: lowBitURL)
        let reference = try GGUFFormat.load(at: referenceURL)

        var compared = 0
        var worst = 1.0
        for name in lowBit.tensorNames where try lowBit.view(of: name).quantisation == .q2_K {
            // A tensor the reference file does not carry, or carries at another
            // shape, is not a comparison — skipped rather than failed.
            guard let theirs = try? floats(reference, name) else { continue }
            let mine = try floats(lowBit, name)
            guard mine.count == theirs.count else { continue }

            // Hoisted: `allSatisfy` is `rethrows`, which `#expect` cannot
            // expand inside a non-throwing call.
            let finite = mine.allSatisfy { $0.isFinite }
            #expect(finite, Comment(rawValue: "\(name) decoded a non-finite weight"))

            let agreement = correlation(mine, theirs)
            worst = Swift.min(worst, agreement)
            compared += 1
            #expect(
                agreement > 0.85,
                Comment(rawValue: "\(name) correlates \(agreement) with the trusted decoding"))
        }
        print("[q2_K] compared \(compared) genuinely Q2_K tensors, worst correlation \(worst)")
        // Without this the suite passes on a file that happens to carry no
        // Q2_K tensor at all, which is exactly how the earlier version was
        // green while exercising nothing.
        #expect(compared > 0, "no tensor in this checkpoint is actually Q2_K")
    }

    /// A tensor decoded entirely to zero would correlate undefined and prove
    /// nothing, so the fixture is checked rather than trusted.
    @Test func `the decoded weights carry signal`() throws {
        let url = try ModelFixtures.require(Self.lowBit, "TinyLlama at Q2_K")
        let weights = try GGUFFormat.load(at: url)
        let decoded = try floats(weights, "blk.0.attn_q.weight")
        let peak = decoded.map(abs).max() ?? 0
        let nonZero = decoded.count(where: { $0 != 0 })
        print("[q2_K] signal: peak \(peak), non-zero \(nonZero) of \(decoded.count)")
        #expect(peak > 1e-4)
        #expect(nonZero > decoded.count / 2)
    }
}
