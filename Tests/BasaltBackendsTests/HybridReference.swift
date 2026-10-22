import BasaltCore
import Foundation

/// An independent, double-precision evaluation of ``HybridModelFixture``, written from the model's definition
/// and sharing no code with the engine: no dispatcher, no backend, no `GatedDeltaNet`.
///
/// It is deliberately naive. Every loop is the textbook one, so a reader can check it against the equations
/// without trusting any optimisation, and a disagreement with the engine has two possible owners and one of
/// them is small enough to read in a sitting.
struct HybridReference {
    typealias Fixture = HybridModelFixture

    private let fixture: Fixture
    private let keyHeadOf: (Int) -> Int

    // State, per block.
    private var history: [[[Double]]] = []  // [block][tap][channel], oldest tap first
    private var delta: [[Double]] = []  // [block][head·valueDim·keyDim]
    private var keys: [[[Double]]] = []  // [block][position][keyValueHeads·headDim]
    private var values: [[[Double]]] = []

    init(_ fixture: Fixture) {
        self.fixture = fixture
        let ratio = Fixture.valueHeads / Fixture.keyHeads
        switch fixture.order {
            case .tiled: keyHeadOf = { $0 % Fixture.keyHeads }
            case .grouped: keyHeadOf = { $0 / ratio }
        }
        let channels = 2 * Fixture.keyHeads * Fixture.keyDimension + Fixture.valueHeads * Fixture.valueDimension
        let blocks = Fixture.isLinear.count
        history = Array(
            repeating: Array(
                repeating: [Double](repeating: 0, count: channels),
                count: Fixture.convolutionWidth - 1), count: blocks)
        delta = Array(
            repeating: [Double](
                repeating: 0, count: Fixture.valueHeads * Fixture.valueDimension * Fixture.keyDimension),
            count: blocks)
        keys = Array(repeating: [], count: blocks)
        values = Array(repeating: [], count: blocks)
    }

    // MARK: - Arithmetic

    private static func sigmoid(_ x: Double) -> Double { 1 / (1 + exp(-x)) }
    private static func silu(_ x: Double) -> Double { x * sigmoid(x) }
    private static func softplus(_ x: Double) -> Double { x > 20 ? x : log(1 + exp(x)) }

    /// `weights` holds `outputs` rows of `inputs`; row `o` produces output `o`.
    private static func multiply(_ weights: [Double], _ input: [Double], outputs: Int) -> [Double] {
        let inputs = input.count
        return (0 ..< outputs)
            .map { row in
                var sum = 0.0
                for column in 0 ..< inputs { sum += weights[row * inputs + column] * input[column] }
                return sum
            }
    }

    private static func rms(_ x: [Double], gain: [Double]) -> [Double] {
        let mean = x.reduce(0) { $0 + $1 * $1 } / Double(x.count)
        let scale = 1 / (mean + Double(Fixture.epsilon)).squareRoot()
        return x.enumerated().map { $0.element * scale * gain[$0.offset] }
    }

    // MARK: - One token

    /// The logits for one token at `position`, advancing every block's state.
    mutating func step(token: Int, position: Int) -> [Double] {
        let width = Fixture.width
        let embeddings = fixture.tensor("token_embd.weight")
        var hidden = Array(embeddings[token * width ..< (token + 1) * width])
        for block in Fixture.isLinear.indices {
            let normalised = Self.rms(hidden, gain: fixture.tensor("blk.\(block).attn_norm.weight"))
            let mixed =
                Fixture.isLinear[block]
                ? linear(block, normalised) : attention(block, normalised, position: position)
            for index in 0 ..< width { hidden[index] += mixed[index] }
            let again = Self.rms(
                hidden, gain: fixture.tensor("blk.\(block).post_attention_norm.weight"))
            let gate = Self.multiply(
                fixture.tensor("blk.\(block).ffn_gate.weight"), again, outputs: Fixture.feedForward)
            let up = Self.multiply(
                fixture.tensor("blk.\(block).ffn_up.weight"), again, outputs: Fixture.feedForward)
            let activated = zip(gate, up).map { Self.silu($0) * $1 }
            let down = Self.multiply(
                fixture.tensor("blk.\(block).ffn_down.weight"), activated, outputs: width)
            for index in 0 ..< width { hidden[index] += down[index] }
        }
        let final = Self.rms(hidden, gain: fixture.tensor("output_norm.weight"))
        return Self.multiply(fixture.tensor("output.weight"), final, outputs: Fixture.vocabulary)
    }

    // MARK: - Gated delta-net block

    private mutating func linear(_ block: Int, _ input: [Double]) -> [Double] {
        let keyWidth = Fixture.keyHeads * Fixture.keyDimension
        let valueWidth = Fixture.valueHeads * Fixture.valueDimension
        let channels = 2 * keyWidth + valueWidth
        let projected = Self.multiply(
            fixture.tensor("blk.\(block).attn_qkv.weight"), input, outputs: channels)
        let gate = Self.multiply(
            fixture.tensor("blk.\(block).attn_gate.weight"), input, outputs: valueWidth)
        let beta =
            Self.multiply(
                fixture.tensor("blk.\(block).ssm_beta.weight"), input, outputs: Fixture.valueHeads
            )
            .map(Self.sigmoid)
        let alpha = Self.multiply(
            fixture.tensor("blk.\(block).ssm_alpha.weight"), input, outputs: Fixture.valueHeads)

        // Depthwise causal convolution over the last `K` raw inputs, then SiLU. The file stores a channel's
        // taps together, and the newest input meets the last tap.
        let taps = fixture.tensor("blk.\(block).ssm_conv1d.weight")
        let window = history[block] + [projected]
        var mixed = [Double](repeating: 0, count: channels)
        for channel in 0 ..< channels {
            var sum = 0.0
            for tap in 0 ..< Fixture.convolutionWidth {
                sum += taps[channel * Fixture.convolutionWidth + tap] * window[tap][channel]
            }
            mixed[channel] = Self.silu(sum)
        }
        history[block] = Array(window.dropFirst())

        var queries = Array(mixed[0 ..< keyWidth])
        var keysOfToken = Array(mixed[keyWidth ..< 2 * keyWidth])
        let valuesOfToken = Array(mixed[2 * keyWidth ..< channels])
        for head in 0 ..< Fixture.keyHeads {
            let range = head * Fixture.keyDimension ..< (head + 1) * Fixture.keyDimension
            for vector in [0, 1] {
                let slice = vector == 0 ? Array(queries[range]) : Array(keysOfToken[range])
                let norm = (slice.reduce(0) { $0 + $1 * $1 } + Double(Fixture.epsilon)).squareRoot()
                for (offset, index) in range.enumerated() {
                    let value = slice[offset] / norm
                    if vector == 0 { queries[index] = value } else { keysOfToken[index] = value }
                }
            }
        }
        queries = queries.map { $0 / Double(Fixture.keyDimension).squareRoot() }

        let bias = fixture.tensor("blk.\(block).ssm_dt.bias")
        let rate = fixture.tensor("blk.\(block).ssm_a")
        let normGain = fixture.tensor("blk.\(block).ssm_norm.weight")
        var output = [Double](repeating: 0, count: valueWidth)
        for head in 0 ..< Fixture.valueHeads {
            let keyHead = keyHeadOf(head)
            let q = Array(
                queries[keyHead * Fixture.keyDimension ..< (keyHead + 1) * Fixture.keyDimension])
            let k = Array(
                keysOfToken[keyHead * Fixture.keyDimension ..< (keyHead + 1) * Fixture.keyDimension])
            let decay = exp(Self.softplus(alpha[head] + bias[head]) * rate[head])
            var read = [Double](repeating: 0, count: Fixture.valueDimension)
            for row in 0 ..< Fixture.valueDimension {
                let start = (head * Fixture.valueDimension + row) * Fixture.keyDimension
                for column in 0 ..< Fixture.keyDimension { delta[block][start + column] *= decay }
                var projection = 0.0
                for column in 0 ..< Fixture.keyDimension {
                    projection += delta[block][start + column] * k[column]
                }
                let error =
                    (valuesOfToken[head * Fixture.valueDimension + row] - projection) * beta[head]
                for column in 0 ..< Fixture.keyDimension {
                    delta[block][start + column] += k[column] * error
                    read[row] += delta[block][start + column] * q[column]
                }
            }
            let normalised = Self.rms(read, gain: normGain)
            for row in 0 ..< Fixture.valueDimension {
                output[head * Fixture.valueDimension + row] =
                    normalised[row] * Self.silu(gate[head * Fixture.valueDimension + row])
            }
        }
        return Self.multiply(
            fixture.tensor("blk.\(block).ssm_out.weight"), output, outputs: Fixture.width)
    }

    // MARK: - Gated attention block

    private mutating func attention(_ block: Int, _ input: [Double], position: Int) -> [Double] {
        let dimension = Fixture.headDimension
        let full = Self.multiply(
            fixture.tensor("blk.\(block).attn_q.weight"), input,
            outputs: 2 * Fixture.heads * dimension)
        var key = Self.multiply(
            fixture.tensor("blk.\(block).attn_k.weight"), input,
            outputs: Fixture.keyValueHeads * dimension)
        let value = Self.multiply(
            fixture.tensor("blk.\(block).attn_v.weight"), input,
            outputs: Fixture.keyValueHeads * dimension)
        let queryGain = fixture.tensor("blk.\(block).attn_q_norm.weight")
        let keyGain = fixture.tensor("blk.\(block).attn_k_norm.weight")

        var queries: [[Double]] = []
        var gates: [[Double]] = []
        for head in 0 ..< Fixture.heads {
            let base = head * 2 * dimension
            queries.append(rotated(Self.rms(Array(full[base ..< base + dimension]), gain: queryGain), position))
            gates.append(Array(full[base + dimension ..< base + 2 * dimension]))
        }
        for head in 0 ..< Fixture.keyValueHeads {
            let range = head * dimension ..< (head + 1) * dimension
            let rotatedKey = rotated(Self.rms(Array(key[range]), gain: keyGain), position)
            for (offset, index) in range.enumerated() { key[index] = rotatedKey[offset] }
        }
        keys[block].append(key)
        values[block].append(value)

        var attended = [Double](repeating: 0, count: Fixture.heads * dimension)
        for head in 0 ..< Fixture.heads {
            let keyValueHead = head * Fixture.keyValueHeads / Fixture.heads
            let range = keyValueHead * dimension ..< (keyValueHead + 1) * dimension
            let scores = keys[block]
                .map { cached in
                    zip(queries[head], cached[range]).reduce(0) { $0 + $1.0 * $1.1 }
                        / Double(dimension).squareRoot()
                }
            let peak = scores.max() ?? 0
            let exponentials = scores.map { exp($0 - peak) }
            let total = exponentials.reduce(0, +)
            for element in 0 ..< dimension {
                var sum = 0.0
                for (index, weight) in exponentials.enumerated() {
                    sum += weight / total * values[block][index][range.lowerBound + element]
                }
                attended[head * dimension + element] = sum * Self.sigmoid(gates[head][element])
            }
        }
        return Self.multiply(
            fixture.tensor("blk.\(block).attn_output.weight"), attended, outputs: Fixture.width)
    }

    /// NeoX rotation of the first `ropeDimension` elements, pairing element `i` with `i + ropeDimension/2`;
    /// the rest of the head is left exactly as it was.
    private func rotated(_ head: [Double], _ position: Int) -> [Double] {
        var result = head
        let half = Fixture.ropeDimension / 2
        for pair in 0 ..< half {
            let angle =
                Double(position) * pow(Double(Fixture.theta), -Double(2 * pair) / Double(Fixture.ropeDimension))
            let cosine = cos(angle)
            let sine = sin(angle)
            result[pair] = head[pair] * cosine - head[pair + half] * sine
            result[pair + half] = head[pair + half] * cosine + head[pair] * sine
        }
        return result
    }
}
