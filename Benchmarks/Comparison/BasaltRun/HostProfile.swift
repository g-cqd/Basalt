// Where a decode token's *host* time goes, itemised.
//
// **Why this exists as a mode rather than as a counter in the engine.** The
// decisive fact about this engine is that a decode step's device time is already
// below llama.cpp's whole per-token budget, so everything left to win is host
// overhead. But "host overhead" is four different things removed by four
// different means — a binding is removed by encoding differently, a 196 KB
// read-back by not reading it back, an argmax by running it on the device — and
// a single wall-minus-device figure cannot say which of them to spend a day on.
//
// **Two windows, and the reason they are not one.** The device terms are taken
// over the generation the caller actually timed. The host terms either side of
// the submission are taken over a separate loop afterwards. That split is not
// tidiness: a loop of back-to-back submissions with no host work between them
// runs the GPU at a different sustained power point than a generation does, and
// this machine's device time for one decode step measured 4.2 ms inside a
// generation against 6.4 ms in such a loop. Reading an encode cost out of the
// second window and a wall clock out of the first produces a negative residual,
// which is how the discrepancy announced itself.
//
// So: anything whose cost depends on the GPU's clock comes from the generation,
// where it was measured against the wall time it is being subtracted from.
// Anything that is pure host arithmetic — the gather, the rotation tables, the
// read-back, the widening, the sampler — comes from the loop, where it can be
// repeated enough times to be measured at all, and where the GPU's clock does
// not enter.
//
//     decode step (the caller's wall clock, over the generation)
//     └── submission          stage, encode, commit, wait   [generation window]
//         ├── device          what the GPU's own clock says [generation window]
//         ├── encode+commit   every encoder call            [generation window]
//         └── round trip      commit→start, end→wake        [generation window]
//     └── boundary            gather, rope, read-back, widen    [profile window]
//     └── sampling            distribution and draw             [profile window]
//     └── stream overhead     whatever is left                  [residual]

import BasaltCore
import Foundation

/// What one region execution cost, split three ways.
struct SubmissionCost {
    var deviceSeconds = 0.0
    var submissionSeconds = 0.0
    var encodeSeconds = 0.0
    var count = 0

    /// Reads the decoder's cumulative counters as they stand.
    init(of decoder: CompiledDecoder) {
        deviceSeconds = decoder.averageDeviceSeconds
        submissionSeconds = decoder.averageSubmissionSeconds
        encodeSeconds = decoder.averageEncodeSeconds
        count = decoder.submissionCount
    }

    init() {}

    /// The mean over the executions between `earlier` and this reading.
    ///
    /// A mean of a window, recovered from two means and their counts, so a
    /// caller can say what one phase cost when the counters have been running
    /// since load.
    ///
    /// - Complexity: O(1).
    func since(_ earlier: SubmissionCost) -> SubmissionCost {
        let made = Swift.max(count - earlier.count, 1)
        func windowed(_ after: Double, _ before: Double) -> Double {
            (after * Double(count) - before * Double(earlier.count)) / Double(made)
        }
        var window = SubmissionCost()
        window.deviceSeconds = windowed(deviceSeconds, earlier.deviceSeconds)
        window.submissionSeconds = windowed(submissionSeconds, earlier.submissionSeconds)
        window.encodeSeconds = windowed(encodeSeconds, earlier.encodeSeconds)
        window.count = made
        return window
    }

    /// Commit to GPU start, and GPU end to this thread waking.
    var roundTripSeconds: Double {
        Swift.max(submissionSeconds - deviceSeconds - encodeSeconds, 0)
    }
}

/// One itemised decode step, in seconds.
struct HostProfile {
    /// Measured over the generation the caller timed.
    var generation: SubmissionCost
    /// Host work either side of the submission: gather, rotation tables,
    /// read-back, widening.
    var boundarySeconds: Double
    /// Turning a logit row into a token, under the run's own policy.
    var samplingSeconds: Double
    /// Repetitions the two host spans were averaged over.
    var iterations: Int

    var json: String {
        func number(_ value: Double) -> String { String(format: "%.9f", value) }
        return """
            {"iterations":\(iterations),\
            "generation_steps":\(generation.count),\
            "device_seconds":\(number(generation.deviceSeconds)),\
            "submission_seconds":\(number(generation.submissionSeconds)),\
            "encode_seconds":\(number(generation.encodeSeconds)),\
            "round_trip_seconds":\(number(generation.roundTripSeconds)),\
            "boundary_seconds":\(number(boundarySeconds)),\
            "sampling_seconds":\(number(samplingSeconds))}
            """
    }
}

extension HostProfile {
    /// Runs `iterations` decode steps and the sampler that follows them, and
    /// reports what the host spent on each.
    ///
    /// Driven straight through ``CompiledDecoder`` rather than through
    /// ``TokenStream``, because the point is to measure the layers *underneath*
    /// the stream: what the stream itself adds is then the difference between
    /// the caller's own per-token wall clock and everything measured here.
    ///
    /// The cache is advanced by every step, exactly as a generation advances it,
    /// so the attention this measures reads a cache of a realistic length.
    ///
    /// - Parameters:
    ///   - generation: the counters differenced across the timed generation,
    ///     which is where every device-dependent term comes from.
    ///   - token: what to embed each step. The same one every time: the
    ///     region's cost does not depend on which row of the table it gathers.
    ///   - firstPosition: absolute position of the first step, which must leave
    ///     `iterations` positions of cache capacity after it.
    /// - Throws: whatever the region throws.
    /// - Complexity: `iterations` forward passes, plus `iterations` samplings.
    static func measure(
        decoder: CompiledDecoder, cache: any KeyValueCache, policy: SamplingPolicy,
        generation: SubmissionCost, token: Int, firstPosition: Int, iterations: Int
    ) throws -> HostProfile {
        // Discarded: the first submission after a pause pays for a command
        // buffer the driver has not recently handed out, and the first sampling
        // pays to fault in the page the row lands on.
        var row = try decoder.logits(token: token, position: firstPosition, cache: cache)

        let before = SubmissionCost(of: decoder)
        let logitsStart = ContinuousClock.now
        for step in 0..<iterations {
            row = try decoder.logits(
                token: token, position: firstPosition + 1 + step, cache: cache)
        }
        let logitsSeconds = seconds(ContinuousClock.now - logitsStart) / Double(iterations)
        // Taken against this loop's own submission cost, not the generation's,
        // so the clock the two were measured at cancels out of the difference.
        let window = SubmissionCost(of: decoder).since(before)

        var generator = SeededGenerator(seed: 0)
        var sink = 0
        let samplingStart = ContinuousClock.now
        for _ in 0..<iterations {
            sink &+= SamplingPolicy.draw(from: policy.distribution(from: row), using: &generator)
        }
        let samplingSeconds = seconds(ContinuousClock.now - samplingStart) / Double(iterations)
        // Read so the loop above cannot be folded away as dead.
        precondition(sink >= 0 || sink < 0)

        return HostProfile(
            generation: generation,
            boundarySeconds: Swift.max(logitsSeconds - window.submissionSeconds, 0),
            samplingSeconds: samplingSeconds, iterations: iterations)
    }
}
