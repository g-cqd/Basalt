import BasaltCore
import Foundation
import Metal
import Synchronization

@testable import BasaltMetal

/// Runs the hybrid kernels one at a time on shared buffers, and keeps the scalar references they are judged
/// against. The references restate the specification the host oracle (`GatedDeltaNet`) implements, in the same
/// operation order; the composite test in `MetalHybridBlockTests` is what ties them to the oracle itself.
struct HybridKernelHarness {
    let context: MetalContext

    init?() {
        guard let backend = MetalFixtures.backend() else { return nil }
        context = backend.context
    }

    func buffer(_ values: [Float]) -> any MTLBuffer {
        let count = Swift.max(values.count, 1) * MemoryLayout<Float>.stride
        guard let buffer = context.emptyBuffer(byteCount: count) else {
            preconditionFailure("no buffer of \(count) bytes")
        }
        unsafe memset(buffer.contents(), 0, count)
        let pointer = unsafe buffer.contents().assumingMemoryBound(to: Float.self)
        for index in values.indices { unsafe pointer[index] = values[index] }
        return buffer
    }

    func floats(_ buffer: any MTLBuffer, count: Int) -> [Float] {
        let pointer = unsafe buffer.contents().assumingMemoryBound(to: Float.self)
        return (0 ..< count).map { unsafe pointer[$0] }
    }

    /// One dispatch on `kernel`, waited on. `buffers` bind at indices 0..., and `parameters` after them; `extra` binds
    /// further buffers at stated indices. Returns the device seconds the dispatch took.
    @discardableResult
    func run<Parameters: BitwiseCopyable>(
        _ kernel: MetalKernel, threadgroups: MTLSize, buffers: [any MTLBuffer],
        parameters: Parameters, extra: [(buffer: any MTLBuffer, index: Int)] = []
    ) throws -> Double {
        guard let commands = context.queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder()
        else { throw HarnessError.noEncoder }
        encoder.setComputePipelineState(context.pipeline(kernel))
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        var copy = parameters
        unsafe encoder.setBytes(&copy, length: MemoryLayout<Parameters>.stride, index: buffers.count)
        for (buffer, index) in extra { encoder.setBuffer(buffer, offset: 0, index: index) }
        // The recurrent kernels declare where they save the state after a chosen token; with no token chosen they never
        // write it, and it is bound to the state itself so that no declared argument is left unbound.
        if extra.isEmpty, kernel == .convolution, buffers.count > 2 {
            encoder.setBuffer(buffers[2], offset: 0, index: 5)
        }
        if extra.isEmpty, kernel == .deltaRule || kernel == .deltaRuleChunked, buffers.count > 6 {
            encoder.setBuffer(buffers[6], offset: 0, index: 9)
        }
        encoder.dispatchThreadgroups(
            threadgroups,
            threadsPerThreadgroup: MTLSize(width: kernel.threadsPerThreadgroup, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { throw error }
        return commands.gpuEndTime - commands.gpuStartTime
    }

    enum HarnessError: Error { case noEncoder }

    /// The largest absolute difference, over the largest magnitude in the reference: a scale-free figure, so one
    /// tolerance reads the same on an output of order one and on one of order a million.
    static func worstRelativeError(_ produced: [Float], _ expected: [Float]) -> Float {
        precondition(produced.count == expected.count)
        var worst: Float = 0
        var scale: Float = 0
        for index in expected.indices where expected[index].isFinite {
            scale = Swift.max(scale, abs(expected[index]))
            if !produced[index].isFinite { return .infinity }
            worst = Swift.max(worst, abs(produced[index] - expected[index]))
        }
        return worst / Swift.max(scale, .leastNormalMagnitude)
    }
}

// MARK: - Scalar references

enum HybridReference {
    /// `[tap][channel]` history and `[channel][tap]` taps, as the kernel and the file hold them.
    static func convolve(
        input: [Float], taps: [Float], history: inout [Float], channels: Int, width: Int,
        tokens: Int
    ) -> [Float] {
        var output = [Float](repeating: 0, count: tokens * channels)
        for channel in 0 ..< channels {
            // One channel's whole walk: the window of the last `width - 1` inputs, then the newest tap first.
            var window = (0 ..< (width - 1)).map { history[$0 * channels + channel] }
            let kernel = Array(taps[(channel * width) ..< ((channel + 1) * width)])
            for token in 0 ..< tokens {
                let newest = input[token * channels + channel]
                var sum = kernel[width - 1] * newest
                for (tap, held) in window.enumerated() { sum += kernel[tap] * held }
                output[token * channels + channel] = sum / (1 + expf(-sum))
                window.removeFirst()
                window.append(newest)
            }
            for (tap, held) in window.enumerated() { history[tap * channels + channel] = held }
        }
        return output
    }

    static func l2Normalise(
        input: [Float], inputStride: Int, heads: Int, keyHeads: Int, dimension: Int, tokens: Int,
        epsilon: Float, queryScale: Float
    ) -> [Float] {
        var output = [Float](repeating: 0, count: tokens * heads * dimension)
        for token in 0 ..< tokens {
            for head in 0 ..< heads {
                let source = token * inputStride + head * dimension
                var sum: Float = 0
                for index in 0 ..< dimension { sum += input[source + index] * input[source + index] }
                let scale = (head < keyHeads ? queryScale : 1) / sqrtf(sum + epsilon)
                for index in 0 ..< dimension {
                    output[(token * heads + head) * dimension + index] = input[source + index] * scale
                }
            }
        }
        return output
    }

    struct Delta {
        var keyHeads: Int
        var valueHeads: Int
        var keyDimension: Int
        var valueDimension: Int
        var grouped: Bool
    }

    /// `S <- S exp(g); d = (v - S k) beta; S <- S + d k^T; o = S q`, per value head and row, per token.
    static func delta(
        _ shape: Delta, qk: [Float], conv: [Float], convStride: Int, beta: [Float], alpha: [Float],
        timeStepBias: [Float], decayRate: [Float], state: inout [Float], tokens: Int
    ) -> [Float] {
        let keyWidth = shape.keyHeads * shape.keyDimension
        let valueWidth = shape.valueHeads * shape.valueDimension
        var output = [Float](repeating: 0, count: tokens * valueWidth)
        let ratio = shape.valueHeads / shape.keyHeads
        for token in 0 ..< tokens {
            for head in 0 ..< shape.valueHeads {
                let keyHead = shape.grouped ? head / ratio : head % shape.keyHeads
                let queryBase = token * 2 * keyWidth + keyHead * shape.keyDimension
                let keyBase = queryBase + keyWidth
                let strength = 1 / (1 + expf(-beta[token * shape.valueHeads + head]))
                let biased = alpha[token * shape.valueHeads + head] + timeStepBias[head]
                let softplus = biased > 20 ? biased : logf(1 + expf(biased))
                let retention = expf(softplus * decayRate[head])
                for row in 0 ..< shape.valueDimension {
                    let start = (head * shape.valueDimension + row) * shape.keyDimension
                    var projected: Float = 0
                    for column in 0 ..< shape.keyDimension {
                        state[start + column] *= retention
                        projected += state[start + column] * qk[keyBase + column]
                    }
                    let value = conv[token * convStride + 2 * keyWidth + head * shape.valueDimension + row]
                    let correction = (value - projected) * strength
                    var read: Float = 0
                    for column in 0 ..< shape.keyDimension {
                        state[start + column] += qk[keyBase + column] * correction
                        read += state[start + column] * qk[queryBase + column]
                    }
                    output[token * valueWidth + head * shape.valueDimension + row] = read
                }
            }
        }
        return output
    }
}
