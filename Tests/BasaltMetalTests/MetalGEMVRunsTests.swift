import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// `gemv_mlx4_runs` against the shipping `gemv_mlx4`, on the same operands.
///
/// **The experiment this decides.** After the register kernel, the encode-ahead
/// and the combine fold, the four-bit GEMVs are 92.6% of the MLX decode
/// region's bytes at 58.2 GB/s of a 62.4 roof, and the shipping kernel's
/// remaining overheads have names: a scale and a bias fetched per *unit* per
/// row where a run layout fetches them per half-group, and an affine applied to
/// every weight where the fold `s·Σqx + b·Σx` applies it per run and shares
/// `Σx` across the simdgroup's four rows. The run kernel spends ten vector fmas
/// per thirty-two weights per row where the shipping form spends sixteen.
///
/// **Raced, not benchmarked apart**: both pipelines from one library, arms
/// alternated inside single submissions' worth of passes, minima kept — the
/// only comparison this machine's windows permit. Correctness is checked to
/// fp32 rounding, not to the bit: the fold reassociates exactly the way the
/// registered split reassociated the reduction, and the tolerance is relative
/// for the reason that suite gives.
///
/// Reports rather than asserts on speed; asserts on arithmetic. Wired into no
/// region — **and the race said no**: 0.757x on the wide shape, 0.775x square,
/// 0.766x skinny, arithmetic correct to 7e-07. The kernel is memory-issue
/// bound, and the strided layout's per-step coalescing — thirty-two adjacent
/// four-byte loads spanning one 128-byte line — beats the fold's forty-percent
/// vector-fma saving. The verdict and its mechanism are recorded on the kernel
/// itself; this suite stays so the number can be re-taken on hardware where
/// the issue-versus-ALU balance differs.
@Suite("The run-layout MLX GEMV")
struct MetalGEMVRunsTests {
    private struct Shape {
        let name: String
        let rows: Int
        let columns: Int
        let groupSize = 64

        var unitsPerRow: Int { columns / 8 }
        var groupsPerRow: Int { columns / groupSize }
        var rowStrideBytes: Int { columns / 2 }
    }

    private struct Operands {
        let weights: any MTLBuffer
        let scales: any MTLBuffer
        let biases: any MTLBuffer
        let x: any MTLBuffer
        let outOld: any MTLBuffer
        let outNew: any MTLBuffer
    }

    /// Deterministic operands with real spread in every plane.
    private func operands(_ shape: Shape, on context: MetalContext) -> Operands? {
        let weightBytes = shape.rows * shape.rowStrideBytes
        let planeCount = shape.rows * shape.groupsPerRow
        guard let weights = context.emptyBuffer(byteCount: weightBytes),
            let scales = context.emptyBuffer(byteCount: planeCount * 2),
            let biases = context.emptyBuffer(byteCount: planeCount * 2),
            let x = context.emptyBuffer(byteCount: shape.columns * 4),
            let outOld = context.emptyBuffer(byteCount: shape.rows * 4),
            let outNew = context.emptyBuffer(byteCount: shape.rows * 4)
        else { return nil }
        var packed = [UInt8](repeating: 0, count: weightBytes)
        for index in packed.indices {
            packed[index] = UInt8((index &* 73 &+ (index >> 5)) & 0xFF)
        }
        var scaleHalves = [Float16](repeating: 0, count: planeCount)
        var biasHalves = [Float16](repeating: 0, count: planeCount)
        for index in 0..<planeCount {
            scaleHalves[index] = Float16(0.003 + Float(index % 23) * 0.0011)
            biasHalves[index] = Float16(Float(index % 17) * 0.013 - 0.1)
        }
        var activations = [Float](repeating: 0, count: shape.columns)
        for index in activations.indices {
            activations[index] = Float(index % 41) * 0.05 - 1.0
        }
        packed.withUnsafeBytes { raw in
            guard let source = raw.baseAddress else { return }
            unsafe weights.contents().copyMemory(from: source, byteCount: raw.count)
        }
        scaleHalves.withUnsafeBytes { raw in
            guard let source = raw.baseAddress else { return }
            unsafe scales.contents().copyMemory(from: source, byteCount: raw.count)
        }
        biasHalves.withUnsafeBytes { raw in
            guard let source = raw.baseAddress else { return }
            unsafe biases.contents().copyMemory(from: source, byteCount: raw.count)
        }
        activations.withUnsafeBytes { raw in
            guard let source = raw.baseAddress else { return }
            unsafe x.contents().copyMemory(from: source, byteCount: raw.count)
        }
        return Operands(
            weights: weights, scales: scales, biases: biases, x: x, outOld: outOld,
            outNew: outNew)
    }

    private func parameters(_ shape: Shape) -> GEMVParams {
        GEMVParams(
            columns: UInt32(shape.columns), rowCount: UInt32(shape.rows),
            rowStride: UInt32(shape.rowStrideBytes), weightOffset: 0,
            unitsPerRow: UInt32(shape.unitsPerRow), groupSize: UInt32(shape.groupSize),
            groupsPerRow: UInt32(shape.groupsPerRow))
    }

    /// Encodes `passes` dispatches of one arm and answers device seconds.
    private func run(
        _ shape: Shape, _ operands: Operands, on context: MetalContext,
        pipeline: any MTLComputePipelineState, out: any MTLBuffer, rowsPerSimdgroup: Int,
        passes: Int
    ) -> Double? {
        guard let commands = context.queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { return nil }
        var params = parameters(shape)
        let groups = (shape.rows + 8 * rowsPerSimdgroup - 1) / (8 * rowsPerSimdgroup)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(operands.weights, offset: 0, index: 0)
        encoder.setBuffer(operands.x, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        unsafe encoder.setBytes(&params, length: MemoryLayout<GEMVParams>.stride, index: 3)
        encoder.setBuffer(operands.scales, offset: 0, index: 4)
        encoder.setBuffer(operands.biases, offset: 0, index: 5)
        encoder.setBuffer(operands.x, offset: 0, index: 6)
        for _ in 0..<passes {
            encoder.dispatchThreadgroups(
                MTLSize(width: groups, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
        }
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.error == nil else { return nil }
        return Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0)
    }

    private func floats(of buffer: any MTLBuffer, count: Int) -> [Float] {
        let raw = unsafe buffer.contents().bindMemory(to: Float.self, capacity: count)
        return unsafe Array(UnsafeBufferPointer(start: raw, count: count))
    }

    private static let shapes = [
        Shape(name: "wide (down-projection)", rows: 896, columns: 4864),
        Shape(name: "square", rows: 896, columns: 896),
        Shape(name: "skinny rows (kv)", rows: 128, columns: 896),
    ]

    @Test("the run layout answers what the shipping kernel answers")
    func matchesTheShippingKernel() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let old = context.pipeline(.gemvMLX4)
        let new = context.pipeline(.gemvMLX4Runs)
        for shape in Self.shapes {
            guard let operands = operands(shape, on: context) else {
                Issue.record("\(shape.name): could not allocate operands")
                return
            }
            guard
                run(shape, operands, on: context, pipeline: old, out: operands.outOld,
                    rowsPerSimdgroup: 4, passes: 1) != nil,
                run(shape, operands, on: context, pipeline: new, out: operands.outNew,
                    rowsPerSimdgroup: 4, passes: 1) != nil
            else {
                Issue.record("\(shape.name): a submission failed")
                return
            }
            let expected = floats(of: operands.outOld, count: shape.rows)
            let produced = floats(of: operands.outNew, count: shape.rows)
            var difference = 0.0
            var magnitude = 0.0
            for row in 0..<shape.rows {
                difference = Swift.max(difference, Double(abs(expected[row] - produced[row])))
                magnitude = Swift.max(magnitude, Double(abs(expected[row])))
                #expect(produced[row].isFinite, "\(shape.name) row \(row) is not finite")
            }
            let relative = difference / Swift.max(magnitude, 1e-9)
            print("[gemv runs] \(shape.name): relative difference \(relative)")
            #expect(relative < 1e-5, "\(shape.name): past fp32 reassociation rounding")
            #expect(magnitude > 1e-3, "\(shape.name): the fixture produced no signal")
        }
    }

    @Test("what the run layout is worth")
    func cost() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let old = context.pipeline(.gemvMLX4)
        let new = context.pipeline(.gemvMLX4Runs)
        print("[gemv runs] device ms for 40 dispatches, minimum of 11 alternated windows")
        for shape in Self.shapes {
            guard let operands = operands(shape, on: context) else { return }
            var best: [String: Double] = [:]
            for index in 0..<11 {
                let arms =
                    index % 2 == 0
                    ? [("old", old, operands.outOld), ("new", new, operands.outNew)]
                    : [("new", new, operands.outNew), ("old", old, operands.outOld)]
                for (arm, pipeline, out) in arms {
                    guard
                        let seconds = run(
                            shape, operands, on: context, pipeline: pipeline, out: out,
                            rowsPerSimdgroup: 4, passes: 40)
                    else {
                        Issue.record("\(shape.name): the \(arm) arm failed")
                        return
                    }
                    best[arm] = Swift.min(best[arm] ?? .infinity, seconds)
                }
            }
            guard let old = best["old"], let new = best["new"], new > 0 else { return }
            print(
                "  \(shape.name): old \(old * 1000) ms, new \(new * 1000) ms, \(old / new)x")
        }
    }

    /// The second experiment: `qmv`'s arithmetic on the shipping mapping.
    ///
    /// Same race, different arm — the memory pattern is the shipping kernel's
    /// by construction, so what this prices is arithmetic order alone: the
    /// affine folded per unit, the activation swizzle and sum shared across
    /// the simdgroup's four rows.
    @Test("qmv's arithmetic on the shipping mapping")
    func qdotArithmetic() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let old = context.pipeline(.gemvMLX4)
        let new = context.pipeline(.gemvMLX4QDot)
        for shape in Self.shapes {
            guard let operands = operands(shape, on: context) else { return }
            guard
                run(shape, operands, on: context, pipeline: old, out: operands.outOld,
                    rowsPerSimdgroup: 4, passes: 1) != nil,
                run(shape, operands, on: context, pipeline: new, out: operands.outNew,
                    rowsPerSimdgroup: 4, passes: 1) != nil
            else {
                Issue.record("\(shape.name): a submission failed")
                return
            }
            let expected = floats(of: operands.outOld, count: shape.rows)
            let produced = floats(of: operands.outNew, count: shape.rows)
            var difference = 0.0
            var magnitude = 0.0
            for row in 0..<shape.rows {
                difference = Swift.max(difference, Double(abs(expected[row] - produced[row])))
                magnitude = Swift.max(magnitude, Double(abs(expected[row])))
                #expect(produced[row].isFinite, "\(shape.name) row \(row) is not finite")
            }
            let relative = difference / Swift.max(magnitude, 1e-9)
            print("[gemv qdot] \(shape.name): relative difference \(relative)")
            #expect(relative < 1e-5, "\(shape.name): past fp32 reassociation rounding")
            var best: [String: Double] = [:]
            for index in 0..<11 {
                let arms =
                    index % 2 == 0
                    ? [("old", old, operands.outOld), ("new", new, operands.outNew)]
                    : [("new", new, operands.outNew), ("old", old, operands.outOld)]
                for (arm, pipeline, out) in arms {
                    guard
                        let seconds = run(
                            shape, operands, on: context, pipeline: pipeline, out: out,
                            rowsPerSimdgroup: 4, passes: 40)
                    else { return }
                    best[arm] = Swift.min(best[arm] ?? .infinity, seconds)
                }
            }
            guard let oldBest = best["old"], let newBest = best["new"], newBest > 0 else {
                return
            }
            print(
                "  \(shape.name): old \(oldBest * 1000) ms, new \(newBest * 1000) ms, "
                    + "\(oldBest / newBest)x")
        }
    }
}
