import BasaltCore

import func Foundation.cosf
import func Foundation.powf
import func Foundation.sinf

/// The pieces a rotary embedding needs, built independently of anything that
/// lowers one.
///
/// **Why the tables are inputs rather than something the graph derives.** A
/// position is not a property of the region — the same compiled block runs at
/// every position — so `cos` and `sin` for the current positions arrive as
/// ordinary fp16 liveins. `theta` and the position list are the caller's, and
/// this type is where a test plays that caller.
///
/// Everything here is in the accelerator's channel-major `[1, C, 1, S]` order:
/// element `(channel, slot)` lives at `channel * S + slot`. That is the
/// transpose of the engine's own convention and getting it wrong produces
/// output of exactly the right shape.
enum RotaryFixture {
    /// `rotate_half` as a dense linear map, in convolution-kernel order
    /// `[Cout, Cin]`.
    ///
    /// The whole trick: `rotate_half` negates one element of each rotated pair
    /// and swaps them, which is a permutation with signs — a fixed matrix of
    /// ±1 and 0. At a head dimension of 128 it is 32 KiB.
    ///
    /// - Complexity: O(*headDimension*²) to allocate, O(*headDimension*) to
    ///   fill.
    static func rotation(headDimension: Int, pairing: RotaryPairing) -> [Float] {
        var matrix = [Float](repeating: 0, count: headDimension * headDimension)
        let half = headDimension / 2
        switch pairing {
            case .halved:
                for index in 0 ..< half {
                    matrix[index * headDimension + index + half] = -1
                    matrix[(index + half) * headDimension + index] = 1
                }
            case .interleaved:
                for pair in 0 ..< half {
                    matrix[2 * pair * headDimension + 2 * pair + 1] = -1
                    matrix[(2 * pair + 1) * headDimension + 2 * pair] = 1
                }
        }
        return matrix
    }

    /// Which inverse frequency a channel rotates at.
    ///
    /// The two pairings differ only here and in ``rotation(headDimension:pairing:)``.
    static func frequencyIndex(
        channel: Int, headDimension: Int, pairing: RotaryPairing
    ) -> Int {
        switch pairing {
            case .halved: channel % (headDimension / 2)
            case .interleaved: channel / 2
        }
    }

    /// `cos` and `sin` for `positions`, in `[1, C, 1, S]` order, tiled across
    /// `heads` because every head rotates at the same frequencies.
    ///
    /// - Complexity: O(*heads* · *headDimension* · *positions*).
    static func tables(
        headDimension: Int, heads: Int, positions: [Int], theta: Float, pairing: RotaryPairing
    ) -> (cosines: [Float], sines: [Float]) {
        let sequence = positions.count
        var head = ([Float](), [Float]())
        head.0.reserveCapacity(headDimension * sequence)
        head.1.reserveCapacity(headDimension * sequence)
        for channel in 0 ..< headDimension {
            let index = frequencyIndex(
                channel: channel, headDimension: headDimension, pairing: pairing)
            let frequency = 1 / powf(theta, Float(2 * index) / Float(headDimension))
            for position in positions {
                head.0.append(cosf(Float(position) * frequency))
                head.1.append(sinf(Float(position) * frequency))
            }
        }
        var cosines: [Float] = []
        var sines: [Float] = []
        cosines.reserveCapacity(head.0.count * heads)
        sines.reserveCapacity(head.1.count * heads)
        for _ in 0 ..< heads {
            cosines += head.0
            sines += head.1
        }
        return (cosines, sines)
    }

    /// The same tables as the oracle's `[token][channel]` matrices, which is the
    /// convention every graph input in the numerical gate is written in.
    ///
    /// - Complexity: O(*heads* · *headDimension* · *positions*).
    static func tableMatrices(
        headDimension: Int, heads: Int, positions: [Int], theta: Float, pairing: RotaryPairing
    ) -> (cosines: [[Double]], sines: [[Double]]) {
        let channels = headDimension * heads
        let flat = tables(
            headDimension: headDimension, heads: heads, positions: positions, theta: theta,
            pairing: pairing)
        func transposed(_ values: [Float]) -> [[Double]] {
            positions.indices.map { slot in
                (0 ..< channels).map { Double(values[$0 * positions.count + slot]) }
            }
        }
        return (transposed(flat.cosines), transposed(flat.sines))
    }

    /// A one-node rope graph over `[1, C, 1, S]`, with the tables as liveins.
    ///
    /// - Complexity: O(1).
    static func graph(
        headDimension: Int, heads: Int, sequence: Int, pairing: RotaryPairing,
        theta: Float = 10000
    ) throws -> ComputeGraph {
        let shape = try GraphFixtures.channelSequence(
            channels: headDimension * heads, sequence: sequence)
        return ComputeGraph(
            name: "rope",
            inputs: [
                GraphFixtures.value("x", shape), GraphFixtures.value("rcos", shape),
                GraphFixtures.value("rsin", shape)
            ],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: .rope, inputs: ["x", "rcos", "rsin"],
                    output: GraphFixtures.value("y", shape),
                    attributes: GraphAttributes(
                        theta: theta, pairing: pairing, headDimension: headDimension))
            ])
    }

    /// Rotary embedding from its definition, over channel-major values.
    ///
    /// Written out here rather than routed through ``ReferenceBackend`` because
    /// this one is used to establish a *spelling*, before any lowering exists —
    /// the numerical gate in ``ANENumericalVerificationTests`` is the one that
    /// goes through the oracle.
    ///
    /// - Complexity: O(*heads* · *headDimension* · *sequence*).
    static func rope(
        _ values: [Float], headDimension: Int, heads: Int, sequence: Int, positions: [Int],
        theta: Float, pairing: RotaryPairing
    ) -> [Float] {
        var result = values
        let half = headDimension / 2
        for head in 0 ..< heads {
            let base = head * headDimension
            for pair in 0 ..< half {
                let frequency = 1 / powf(theta, Float(2 * pair) / Float(headDimension))
                let (first, second) =
                    switch pairing {
                        case .interleaved: (base + 2 * pair, base + 2 * pair + 1)
                        case .halved: (base + pair, base + pair + half)
                    }
                for slot in 0 ..< sequence {
                    let angle = Float(positions[slot]) * frequency
                    let (cosine, sine) = (cosf(angle), sinf(angle))
                    let a = values[first * sequence + slot]
                    let b = values[second * sequence + slot]
                    result[first * sequence + slot] = a * cosine - b * sine
                    result[second * sequence + slot] = a * sine + b * cosine
                }
            }
        }
        return result
    }
}
