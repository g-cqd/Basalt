import func Foundation.expf
import func Foundation.logf
import func Foundation.sqrtf

/// One linear-attention block's recurrence, on the host: a causal convolution, a gated delta rule, and the
/// gated normalisation, run over the tokens of a chunk in order.
///
/// The projections around it are ordinary matrix multiplies and go through the dispatcher; this is the part
/// with no matrix multiply in it, and the part that cannot be reordered, since every token reads the state the
/// one before it wrote.
///
/// For one value head with state `S` (a `valueHeadDimension × keyHeadDimension` matrix), key `k`, value `v`,
/// query `q`, write strength `β` and decay `exp(g)`:
///
///     S ← S · exp(g)
///     d ← (v − S·k) · β
///     S ← S + d ⊗ k
///     o ← S · q
///
/// The state forgets by `exp(g)`, then is corrected toward `v` along the direction `k` rather than having `v`
/// added on top, which is what keeps its norm bounded over a context of any length.
struct GatedDeltaNet: Sendable {
    let geometry: LinearAttentionGeometry
    let epsilon: Float

    /// Tap-major, `[tap][channel]`, so the convolution's inner loop walks contiguous memory.
    let convolutionTaps: [Float]
    let timeStepBias: [Float]

    /// The decay rate `A`, already negative.
    let decayRate: [Float]
    let normalisationGain: [Float]

    func run(
        tokens: Int, projections: Projections,
        convolutionState: inout MutableTensor, deltaState: inout MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let valueWidth = geometry.valueWidth
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([valueWidth, tokens]))
        var mixed = [Float](repeating: 0, count: geometry.convolutionChannels)
        var scratch = [Float](repeating: 0, count: valueWidth)
        convolutionState.withMutableSpan(of: Float.self) { history in
            deltaState.withMutableSpan(of: Float.self) { delta in
                output.withMutableSpan(of: Float.self) { destination in
                    for token in 0 ..< tokens {
                        convolve(token: token, projections: projections, history: &history, into: &mixed)
                        normaliseQueriesAndKeys(&mixed)
                        updateState(
                            token: token, mixed: mixed, projections: projections, state: &delta,
                            into: &scratch)
                        gate(
                            token: token, rawOutput: scratch, projections: projections,
                            into: &destination)
                    }
                }
            }
        }
        return output
    }

    /// The projections of a chunk, as the dispatcher produced them: each is `tokens` rows of its own width.
    struct Projections {
        let mixed: [Float]
        let gate: [Float]
        let beta: [Float]
        let alpha: [Float]
    }

    // MARK: - Convolution

    /// `K` taps over the last `K` inputs, the newest being this token's, then a SiLU.
    private func convolve(
        token: Int, projections: Projections, history: inout MutableSpan<Float>,
        into mixed: inout [Float]
    ) {
        let channels = geometry.convolutionChannels
        let width = geometry.convolutionWidth
        let base = token * channels
        for channel in 0 ..< channels {
            var sum =
                convolutionTaps[(width - 1) * channels + channel]
                * projections.mixed[base + channel]
            for tap in 0 ..< (width - 1) {
                sum += convolutionTaps[tap * channels + channel] * history[tap * channels + channel]
            }
            mixed[channel] = sum / (1 + expf(-sum))
        }
        // Slide the window one token: the oldest input leaves, this one enters.
        for tap in 0 ..< (width - 2) {
            for channel in 0 ..< channels {
                history[tap * channels + channel] = history[(tap + 1) * channels + channel]
            }
        }
        for channel in 0 ..< channels {
            history[(width - 2) * channels + channel] = projections.mixed[base + channel]
        }
    }

    // MARK: - Normalisation of queries and keys

    /// An L2 normalisation per head, `x / sqrt(Σx² + ε)`, then the query alone scaled by `1/sqrt(keyDim)`.
    private func normaliseQueriesAndKeys(_ mixed: inout [Float]) {
        let dimension = geometry.keyHeadDimension
        let queryScale = 1 / Float(dimension).squareRoot()
        for part in 0 ..< 2 {
            for head in 0 ..< geometry.keyHeadCount {
                let base = part * geometry.keyWidth + head * dimension
                var sum: Float = 0
                for index in 0 ..< dimension { sum += mixed[base + index] * mixed[base + index] }
                let scale = (part == 0 ? queryScale : 1) / sqrtf(sum + epsilon)
                for index in 0 ..< dimension { mixed[base + index] *= scale }
            }
        }
    }

    // MARK: - Delta rule

    private func updateState(
        token: Int, mixed: [Float], projections: Projections, state: inout MutableSpan<Float>,
        into output: inout [Float]
    ) {
        let keyDimension = geometry.keyHeadDimension
        let valueDimension = geometry.valueHeadDimension
        let heads = geometry.valueHeadCount
        for head in 0 ..< heads {
            let keyHead = geometry.keyHead(forValueHead: head)
            let queryBase = keyHead * keyDimension
            let keyBase = geometry.keyWidth + keyHead * keyDimension
            let valueBase = 2 * geometry.keyWidth + head * valueDimension
            let strength = 1 / (1 + expf(-projections.beta[token * heads + head]))
            let biased = projections.alpha[token * heads + head] + timeStepBias[head]
            // The softplus saturates to the identity; the guard keeps `expf` finite.
            let softplus = biased > 20 ? biased : logf(1 + expf(biased))
            let retention = expf(softplus * decayRate[head])
            let stateBase = head * valueDimension * keyDimension
            for row in 0 ..< valueDimension {
                let start = stateBase + row * keyDimension
                var projected: Float = 0
                for column in 0 ..< keyDimension {
                    state[start + column] *= retention
                    projected += state[start + column] * mixed[keyBase + column]
                }
                let correction = (mixed[valueBase + row] - projected) * strength
                var read: Float = 0
                for column in 0 ..< keyDimension {
                    state[start + column] += mixed[keyBase + column] * correction
                    read += state[start + column] * mixed[queryBase + column]
                }
                output[head * valueDimension + row] = read
            }
        }
    }

    // MARK: - Gated normalisation

    /// `rmsnorm(o) · gain · silu(z)` over each value head.
    private func gate(
        token: Int, rawOutput: [Float], projections: Projections,
        into destination: inout MutableSpan<Float>
    ) {
        let dimension = geometry.valueHeadDimension
        let width = geometry.valueWidth
        for head in 0 ..< geometry.valueHeadCount {
            let base = head * dimension
            var sum: Float = 0
            for index in 0 ..< dimension { sum += rawOutput[base + index] * rawOutput[base + index] }
            let scale = 1 / sqrtf(sum / Float(dimension) + epsilon)
            for index in 0 ..< dimension {
                let z = projections.gate[token * width + base + index]
                destination[token * width + base + index] =
                    rawOutput[base + index] * scale * normalisationGain[index]
                    * (z / (1 + expf(-z)))
            }
        }
    }
}
