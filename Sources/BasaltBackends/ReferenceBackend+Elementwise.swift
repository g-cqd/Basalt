import BasaltCore
import func Foundation.cosf
import func Foundation.erff
import func Foundation.expf
import func Foundation.powf
import func Foundation.sinf
import func Foundation.tanhf

/// The pointwise and reduction primitives, written as their definitions.
///
/// Each one is the formula from the paper it comes from, transcribed. Where a
/// faster form exists — a fused normalisation, an online softmax, a rotation
/// table computed once per sequence — it is deliberately not used here, because
/// the value of an oracle is that it shares no algebra with the thing it
/// checks.
extension ReferenceBackend {
    /// Root-mean-square normalisation: `x / sqrt(mean(x²) + ε) * gain`.
    ///
    /// The epsilon goes inside the square root, which is where every
    /// implementation this engine must agree with puts it. Outside, it would
    /// change the result by about half a percent at typical magnitudes — small
    /// enough to look like rounding and large enough to shift a logit ranking.
    ///
    /// - Precondition: `output` matches the input's element count and is fp32.
    /// - Complexity: O(*rows* · *rowLength*), two passes per row, no allocation.
    public func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let rowLength = request.rowLength
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        var gain: [Float]?
        if let source = request.gain { gain = try Self.materialise(source) }
        guard rowLength > 0 else { return }
        let epsilon = request.epsilon

        output.withMutableSpan(of: Float.self) { destination in
            for row in 0..<(values.count / rowLength) {
                let base = row * rowLength
                var sumOfSquares: Float = 0
                for index in 0..<rowLength {
                    sumOfSquares += values[base + index] * values[base + index]
                }
                let scale = 1 / (sumOfSquares / Float(rowLength) + epsilon).squareRoot()
                for index in 0..<rowLength {
                    destination[base + index] =
                        values[base + index] * scale * (gain?[index] ?? 1)
                }
            }
        }
    }

    /// Row-wise softmax, scaled, optionally softcapped and optionally causally
    /// masked.
    ///
    /// The maximum is subtracted before exponentiating. That is not an
    /// optimisation: attention scores before softmax routinely exceed 88, and
    /// `expf(89)` overflows fp32, so the naive form returns infinity and then
    /// NaN for a prompt of ordinary length.
    ///
    /// ``SoftmaxRequest/softcap`` is applied to the *scaled* score and before
    /// everything else, which is the order both references use and the only one
    /// that squashes at the magnitude the checkpoint was trained at. The
    /// subtraction of the maximum still happens afterwards, and is still
    /// needed: `cap · tanh` bounds the scores at ±`cap`, and a Gemma 2's cap of
    /// 50 is comfortably past where `expf` overflows.
    ///
    /// - Complexity: O(*rows* · *rowLength*), three passes per row, plus one
    ///   `tanhf` per visible score when the checkpoint caps them.
    public func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let rowLength = request.rowLength
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        guard rowLength > 0 else { return }
        let scale = request.scale
        let causalOffset = request.causalOffset
        let cap = request.softcap
        // The reciprocal is multiplied rather than the cap divided, matching
        // llama.cpp's `ggml_scale(kq, 1/cap)`; at fp32 the two differ in the
        // last bit and this package is measured against llama.cpp.
        let reciprocal = cap.map { 1 / $0 } ?? 1

        /// One score, scaled and squashed — the value the exponential sees.
        @inline(__always)
        func score(_ raw: Float) -> Float {
            let scaled = raw * scale
            guard let cap else { return scaled }
            return cap * tanhf(scaled * reciprocal)
        }

        output.withMutableSpan(of: Float.self) { destination in
            for row in 0..<(values.count / rowLength) {
                let base = row * rowLength
                // The mask is applied as a bound on the loop rather than as an
                // additive -inf tensor: for a 4096-token prefill that tensor
                // would be 32 MiB of fp16 whose only job is to be added to
                // zero.
                let limit = causalOffset.map { min(rowLength, row + $0 + 1) } ?? rowLength
                var maximum = -Float.infinity
                for index in 0..<limit {
                    maximum = max(maximum, score(values[base + index]))
                }
                var total: Float = 0
                for index in 0..<limit {
                    let weight = expf(score(values[base + index]) - maximum)
                    destination[base + index] = weight
                    total += weight
                }
                let normaliser = total > 0 ? 1 / total : 0
                for index in 0..<limit {
                    destination[base + index] *= normaliser
                }
                for index in limit..<rowLength {
                    destination[base + index] = 0
                }
            }
        }
    }

    /// Rotary position embedding.
    ///
    /// **The frequency series is a table, and where it comes from is the
    /// caller's business.** When ``RotaryRequest/inverseFrequencies`` is absent
    /// this derives the series from `theta` exactly as the paper states it, one
    /// `powf` per rotated pair — the definition, and the slowest thing in this
    /// file. When it is present the derivation has already happened once for the
    /// whole model, which is both the cheaper arrangement and the only one in
    /// which a long-context scaling scheme is expressible: every such scheme is a
    /// different series and nothing else, so a kernel that computed its own could
    /// never be told about one.
    ///
    /// The table is hoisted out of the position and head loops either way, since
    /// it depends on neither. That is not a cleverness an oracle should avoid: it
    /// is the same arithmetic evaluated in the same order, and the alternative
    /// was recomputing an identical value `positions · heads` times.
    ///
    /// - Complexity: O(*positions* · *heads* · *headDim*), plus O(*headDim*)
    ///   for the series when it is not supplied.
    public func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        let headDimension = request.headDimension
        let half = headDimension / 2
        let theta = request.theta
        let pairing = request.pairing
        let positions = request.positions
        let headCount = request.headCount
        let frequencies =
            request.inverseFrequencies
            ?? (0..<half).map { 1 / powf(theta, Float(2 * $0) / Float(headDimension)) }

        output.withMutableSpan(of: Float.self) { destination in
            for (positionIndex, position) in positions.enumerated() {
                for head in 0..<headCount {
                    let base = (positionIndex * headCount + head) * headDimension
                    for pair in 0..<half {
                        let angle = Float(position) * frequencies[pair]
                        let cosine = cosf(angle)
                        let sine = sinf(angle)
                        // The two layouts differ only in which elements pair
                        // up. Both are in the wild, the shapes are identical,
                        // and choosing wrongly gives fluent text that ignores
                        // word order — so the choice is carried, never guessed.
                        let (first, second) =
                            switch pairing {
                            case .interleaved: (base + 2 * pair, base + 2 * pair + 1)
                            case .halved: (base + pair, base + pair + half)
                            }
                        let x = values[first]
                        let y = values[second]
                        destination[first] = x * cosine - y * sine
                        destination[second] = x * sine + y * cosine
                    }
                }
            }
        }
    }

    /// SiLU or GeLU, gated or not.
    ///
    /// When a gate is supplied the result is `f(gate) * input`, which is the
    /// order Llama's feed-forward uses: the non-linearity is applied to the
    /// gate projection and multiplies the up projection, not the other way
    /// round.
    ///
    /// - Complexity: O(*n*), one pass.
    public func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        var gate: [Float]?
        if let source = request.gate { gate = try Self.materialise(source) }
        let kind = request.kind

        output.withMutableSpan(of: Float.self) { destination in
            for index in 0..<values.count {
                let argument = gate?[index] ?? values[index]
                let activated = Self.apply(kind, argument)
                destination[index] = gate == nil ? activated : activated * values[index]
            }
        }
    }

    /// One scalar through one non-linearity.
    ///
    /// `gelu` is the exact error-function form and `geluTanh` the approximation
    /// some models were trained against. They differ by up to 0.003 absolute,
    /// which is small until it is the difference between two token logits, so
    /// they are separate cases rather than one with a flag.
    static func apply(_ kind: ActivationFunction, _ x: Float) -> Float {
        switch kind {
        case .silu: x / (1 + expf(-x))
        case .gelu: 0.5 * x * (1 + erff(x * 0.707_106_78))
        case .geluTanh:
            0.5 * x * (1 + tanhf(0.797_884_56 * (x + 0.044_715 * x * x * x)))
        }
    }
}
