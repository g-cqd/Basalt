import BasaltBackends
import BasaltFormats
import Foundation
import Metal
import Synchronization
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// `attention_split2_*` against a host oracle in Double, and the shares of a
/// shipping decode region's device time. The oracle computes plain two-pass
/// softmax attention; the kernel is the online form blocked four positions per
/// pass, so they agree to fp32 rounding and no further. The cases sit at the
/// edges of the blocking: lengths off the block, rings that wrap, a wrap
/// inside one block.
@Suite("The split reduction")
struct MetalAttentionSplitTests {
    private struct Shape: Sendable {
        var heads: Int
        var keyValueHeads: Int
        var headDimension = 64
        var length: Int
        var start: Int

        var capacity: Int { Swift.max(length, 1) + 224 }
        var scratchFloats: Int { (headDimension + 2) * 8 }
        var planeElements: Int { keyValueHeads * capacity * headDimension }
        var queryElements: Int { heads * headDimension }
    }

    private struct Operands {
        let keys: any MTLBuffer
        let values: any MTLBuffer
        let queries: any MTLBuffer
        let output: any MTLBuffer
        let keyPlane: [Float16]
        let valuePlane: [Float16]
        let query: [Float]
    }

    /// Deterministic ramps with three different periods, so no score ties
    /// another and the running maximum genuinely rescales.
    private func operands(_ shape: Shape, on context: MetalContext) -> Operands? {
        guard let keys = context.emptyBuffer(byteCount: shape.planeElements * 2),
            let values = context.emptyBuffer(byteCount: shape.planeElements * 2),
            let queries = context.emptyBuffer(byteCount: shape.queryElements * 4),
            let output = context.emptyBuffer(byteCount: shape.queryElements * 4)
        else { return nil }
        var keyPlane = [Float16](repeating: 0, count: shape.planeElements)
        var valuePlane = [Float16](repeating: 0, count: shape.planeElements)
        for index in keyPlane.indices {
            keyPlane[index] = Float16(Float(index % 61) * 0.031 - 0.9)
            valuePlane[index] = Float16(Float(index % 47) * 0.041 - 0.8)
        }
        var query = [Float](repeating: 0, count: shape.queryElements)
        for index in query.indices { query[index] = Float(index % 37) * 0.05 - 0.9 }
        keyPlane.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe keys.contents().copyMemory(from: base, byteCount: source.count)
        }
        valuePlane.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe values.contents().copyMemory(from: base, byteCount: source.count)
        }
        query.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe queries.contents().copyMemory(from: base, byteCount: source.count)
        }
        return Operands(
            keys: keys, values: values, queries: queries, output: output,
            keyPlane: keyPlane, valuePlane: valuePlane, query: query)
    }

    private func parameters(_ shape: Shape) -> AttentionParams {
        AttentionParams(
            headCount: UInt32(shape.heads), keyValueHeadCount: UInt32(shape.keyValueHeads),
            headDimension: UInt32(shape.headDimension), length: UInt32(shape.length),
            tokenCount: 1, capacity: UInt32(shape.capacity), start: UInt32(shape.start),
            layer: 0, scale: 1.0 / Float(shape.headDimension).squareRoot())
    }

    private func run(
        _ shape: Shape, _ operands: Operands, on context: MetalContext,
        split: any MTLComputePipelineState
    ) -> [Float]? {
        guard let commands = context.queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { return nil }
        var block = parameters(shape)
        encoder.setComputePipelineState(split)
        encoder.setBuffer(operands.queries, offset: 0, index: 0)
        encoder.setBuffer(operands.keys, offset: 0, index: 1)
        encoder.setBuffer(operands.values, offset: 0, index: 2)
        encoder.setBuffer(operands.output, offset: 0, index: 3)
        unsafe encoder.setBytes(&block, length: MemoryLayout<AttentionParams>.stride, index: 4)
        encoder.setThreadgroupMemoryLength(shape.scratchFloats * 4, index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: shape.heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.error == nil else { return nil }
        let raw = unsafe operands.output.contents()
            .bindMemory(
                to: Float.self, capacity: shape.queryElements)
        return unsafe Array(UnsafeBufferPointer(start: raw, count: shape.queryElements))
    }

    /// Two-pass softmax attention in Double from the same fp16 planes.
    private func oracle(_ shape: Shape, _ operands: Operands) -> [Float] {
        let hd = shape.headDimension
        let group = shape.heads / shape.keyValueHeads
        let scale = Double(1.0 / Float(hd).squareRoot())
        var out = [Float](repeating: 0, count: shape.queryElements)
        for head in 0 ..< shape.heads {
            let kvHead = head / group
            var scores = [Double](repeating: 0, count: shape.length)
            for at in 0 ..< shape.length {
                let slot = (shape.start + at) % shape.capacity
                let base = (kvHead * shape.capacity + slot) * hd
                var dot = 0.0
                for i in 0 ..< hd {
                    dot +=
                        Double(operands.query[head * hd + i])
                        * Double(Float(operands.keyPlane[base + i]))
                }
                scores[at] = dot * scale
            }
            let peak = scores.max() ?? 0
            var denominator = 0.0
            var accumulator = [Double](repeating: 0, count: hd)
            for at in 0 ..< shape.length {
                let weight = exp(scores[at] - peak)
                denominator += weight
                let slot = (shape.start + at) % shape.capacity
                let base = (kvHead * shape.capacity + slot) * hd
                for i in 0 ..< hd {
                    accumulator[i] += weight * Double(Float(operands.valuePlane[base + i]))
                }
            }
            for i in 0 ..< hd { out[head * hd + i] = Float(accumulator[i] / denominator) }
        }
        return out
    }

    private static let cases: [(name: String, shape: Shape)] = [
        ("Qwen2 at 800", Shape(heads: 14, keyValueHeads: 2, length: 800, start: 0)),
        ("SmolLM2 at 800", Shape(heads: 9, keyValueHeads: 3, length: 800, start: 0)),
        (
            "Qwen3 at 800, head 128",
            Shape(heads: 16, keyValueHeads: 8, headDimension: 128, length: 800, start: 0)
        ),
        ("one position", Shape(heads: 9, keyValueHeads: 3, length: 1, start: 0)),
        ("a partial block", Shape(heads: 9, keyValueHeads: 3, length: 7, start: 0)),
        ("an odd length", Shape(heads: 14, keyValueHeads: 2, length: 813, start: 0)),
        ("a wrapped ring", Shape(heads: 14, keyValueHeads: 2, length: 800, start: 900)),
        ("a wrap inside a block", Shape(heads: 9, keyValueHeads: 3, length: 5, start: 222)),
        ("a mid-size ring", Shape(heads: 9, keyValueHeads: 3, length: 300, start: 0))
    ]

    @Test("it answers what the host oracle answers")
    func matchesTheOracle() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        for (name, shape) in Self.cases {
            guard
                let pipeline = context.flashPipelines.splitPair(
                    headDimension: shape.headDimension)?
                    .float16
            else {
                Issue.record("\(name): this device declined attention_split2_f16")
                return
            }
            guard let operands = operands(shape, on: context),
                let answered = run(shape, operands, on: context, split: pipeline)
            else {
                Issue.record("\(name): a submission failed")
                return
            }
            let expected = oracle(shape, operands)
            var difference = 0.0
            var magnitude = 0.0
            for index in expected.indices {
                difference = Swift.max(
                    difference, Double(abs(expected[index] - answered[index])))
                magnitude = Swift.max(magnitude, Double(abs(expected[index])))
                #expect(answered[index].isFinite, "\(name): the kernel produced a non-finite")
            }
            let relative = difference / Swift.max(magnitude, 1e-9)
            print("[split2] \(name): relative difference \(relative)")
            #expect(
                relative < 1e-4,
                "\(name): the kernel disagrees with the oracle by \(relative)")
            // An all-zero output would pass the comparison while proving
            // nothing, so the fixture is checked rather than trusted.
            #expect(magnitude > 1e-3, "\(name): the fixture produced no signal to compare")
        }
    }

    /// Absent on a machine that has not fetched them; every test that wants
    /// one returns quietly.
    private static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    private func compile(
        model name: String, context: Int
    ) async throws -> (region: MetalCompiledGraph, cache: MetalKeyValueCache)? {
        let url = Self.models.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let backend = MetalFixtures.backend() else { return nil }
        let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self]).load(at: url)
        let architecture = weights.architecture
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: architecture, capacity: context + 64,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 32)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let prepared = await model.preparingDecode(over: cache)
        guard let decoder = prepared.model.compiledDecoder,
            let compiled = decoder.compiled as? MetalCompiledGraph
        else { return nil }
        for position in 0 ..< context {
            _ = try decoder.logits(
                token: position % architecture.vocabularySize, position: position, cache: cache)
        }
        return (compiled, cache)
    }

    /// What the barriers between a decode region's groups cost, which is the
    /// question left when the kernels inside the groups run near their
    /// ceilings alone. Arms alternate within each pass so both meet the same
    /// window of the machine, and minima are kept for the usual one-sided
    /// contamination reason.
    @Test("what the group boundaries cost a decode region")
    func regionBubble() async throws {
        for name in [
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
            "SmolLM2-135M-Instruct-Q4_K_M.gguf"
        ] {
            guard let built = try await compile(model: name, context: 800) else { continue }
            let region = built.region
            var withBarriers = Double.infinity
            var without = Double.infinity
            var gemvOnly = Double.infinity
            var gemvOnlyFree = Double.infinity
            let others = Set(MetalGraphStep.Category.allCases).subtracting([.gemv])
            for pass in 0 ..< 11 {
                let on = try region.probeDeviceSeconds(
                    omitting: [], cache: built.cache, iterations: 1)
                let off = try region.probeDeviceSeconds(
                    omitting: [], cache: built.cache, iterations: 1, barriers: false)
                let gOn = try region.probeDeviceSeconds(
                    omitting: others, cache: built.cache, iterations: 1)
                let gOff = try region.probeDeviceSeconds(
                    omitting: others, cache: built.cache, iterations: 1, barriers: false)
                if pass >= 2 {
                    withBarriers = Swift.min(withBarriers, on)
                    without = Swift.min(without, off)
                    gemvOnly = Swift.min(gemvOnly, gOn)
                    gemvOnlyFree = Swift.min(gemvOnlyFree, gOff)
                }
            }
            let empty = try region.probeEmptySeconds()
            let groups = region.program.groups.count
            let bubble = (withBarriers - without) * 1000
            print(
                "[bubble] \(name) @ 800: \(region.program.steps.count) steps in "
                    + "\(groups) groups\n"
                    + "  whole, barriers on   \(withBarriers * 1000) ms\n"
                    + "  whole, barriers off  \(without * 1000) ms   "
                    + "bubble \(bubble) ms = \(bubble * 1000 / Double(groups)) us/boundary\n"
                    + "  gemv only, on        \(gemvOnly * 1000) ms\n"
                    + "  gemv only, off       \(gemvOnlyFree * 1000) ms\n"
                    + "  empty floor          \(empty * 1000) ms")
            #expect(withBarriers > 0)
        }
    }

    /// The region's GEMV steps timed one shape class at a time, barrier-free,
    /// against the bytes that class streams — so an in-region rate can be laid
    /// beside the same kernel's isolated rate and the difference located
    /// instead of inferred. An instrument, not an assertion.
    ///
    /// **Read one run's classes only against each other, never across runs.**
    /// The first use of this instrument measured the gate/up class at 37 GB/s
    /// and the sag looked structural; `regionMarginal`, minutes later in a
    /// cooler window, measured the same fifty-six steps at 50.5 — the isolated
    /// rate exactly. This machine's sustained-load drift reaches 30%, which is
    /// larger than everything this file goes looking for.
    @Test("in-region GEMV rate, per shape class")
    func regionGEMVClasses() async throws {
        guard
            let built = try await compile(
                model: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", context: 800)
        else { return }
        let region = built.region
        let steps = region.program.steps
        var classes: [String: (indices: [Int], bytes: Int)] = [:]
        for (index, step) in steps.enumerated() where step.category == .gemv {
            guard case .gemv(let gp) = step.payload else { continue }
            let label = "\(gp.rowCount) x \(gp.columns), stride \(gp.rowStride)"
            var entry = classes[label] ?? ([], 0)
            entry.indices.append(index)
            entry.bytes += Int(gp.rowCount) * Int(gp.rowStride)
            classes[label] = entry
        }
        let empty = try region.probeEmptySeconds()
        var lines = ["[gemv classes] Qwen2.5-1.5B @ 800, barrier-free, minima of 9"]
        var totalBytes = 0
        var totalSeconds = 0.0
        for (label, entry) in classes.sorted(by: { $0.value.bytes > $1.value.bytes }) {
            let seconds =
                try region.probeStepsSeconds(
                    entry.indices, cache: built.cache, iterations: 9) - empty
            let rate = Double(entry.bytes) / seconds / 1e9
            totalBytes += entry.bytes
            totalSeconds += seconds
            lines.append(
                "  \(label): \(entry.indices.count) steps, "
                    + "\(Double(entry.bytes) / 1e6) MB, \(seconds * 1000) ms, "
                    + "\(rate) GB/s")
        }
        lines.append(
            "  sum of classes \(totalSeconds * 1000) ms over "
                + "\(Double(totalBytes) / 1e6) MB")
        let together =
            try region.probeStepsSeconds(
                steps.indices.filter { steps[$0].category == .gemv }, cache: built.cache,
                iterations: 9) - empty
        lines.append(
            "  all gemv steps in one run \(together * 1000) ms = "
                + "\(Double(totalBytes) / 1e9 / together) GB/s")
        print(lines.joined(separator: "\n"))
        #expect(totalBytes > 0)
    }

    /// The gate/up class at 1, 2, ... N steps, with the marginal step derived
    /// the way GPURoof derives it — (t(N) - t(1)) / (N - 1) — so a per-run
    /// constant and a per-byte rate separate instead of blending.
    @Test("in-region marginal rate of the gate/up class")
    func regionMarginal() async throws {
        guard
            let built = try await compile(
                model: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", context: 800)
        else { return }
        let region = built.region
        let steps = region.program.steps
        var indices: [Int] = []
        var stepBytes = 0
        for (index, step) in steps.enumerated() where step.category == .gemv {
            guard case .gemv(let gp) = step.payload,
                gp.rowCount == 8960, gp.columns == 1536
            else { continue }
            indices.append(index)
            stepBytes = Int(gp.rowCount) * Int(gp.rowStride)
        }
        var lines = ["[marginal] gate/up in-region, \(indices.count) steps of \(Double(stepBytes) / 1e6) MB"]
        var one = 0.0
        for count in [1, 2, 4, 8, 16, 32, indices.count] {
            let subset = Array(indices.prefix(count))
            let seconds = try region.probeStepsSeconds(
                subset, cache: built.cache, iterations: 9)
            if count == 1 { one = seconds }
            let marginal = count > 1 ? (seconds - one) / Double(count - 1) : seconds
            lines.append(
                "  \(count) steps: \(seconds * 1000) ms, marginal "
                    + "\(marginal * 1e6) us = \(Double(stepBytes) / 1e9 / marginal) GB/s")
        }
        print(lines.joined(separator: "\n"))
        #expect(!indices.isEmpty)
    }

    /// Whether each checkpoint's decode actually chains, and why not when it
    /// does not — the difference between one submission per token and one per
    /// eight, which is where the host gap lives.
    @Test("which models chain")
    func whoChains() async throws {
        for name in [
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
            "SmolLM2-135M-Instruct-Q4_K_M.gguf", "qwen2.5-0.5b-instruct-q8_0.gguf"
        ] {
            let url = Self.models.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            guard let backend = MetalFixtures.backend() else { return }
            let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
                .load(at: url)
            let model = try LanguageModel(
                weights: weights,
                dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
            let shape = try KeyValueCacheShape(
                architecture: weights.architecture, capacity: 864,
                storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 32)
            let cache = try MetalKeyValueCache(shape: shape, on: backend)
            let prepared = await model.preparingDecode(over: cache)
            let steps = prepared.model.compiledDecoder?.chainedSteps ?? -1
            print(
                "[chains] \(name): chainedSteps \(steps)"
                    + (prepared.declined.map { " — \($0)" } ?? ""))
        }
    }

    /// What one submission costs beside its device time: the wall clock of a
    /// probe pass minus the GPU interval is host encode, commit and wake — the
    /// part of a token pipelining across command buffers could hide.
    @Test("host time beside device time, per submission")
    func hostGap() async throws {
        for name in [
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "SmolLM2-135M-Instruct-Q4_K_M.gguf"
        ] {
            guard let built = try await compile(model: name, context: 800) else { continue }
            let passes = 16
            var device = 0.0
            let start = ContinuousClock.now
            for _ in 0 ..< passes {
                device += try built.region.probeDeviceSeconds(
                    omitting: [], cache: built.cache, iterations: 1)
            }
            let wall =
                Double(
                    (ContinuousClock.now - start).components.attoseconds) / 1e18
                + Double((ContinuousClock.now - start).components.seconds) * 0
            let seconds = (ContinuousClock.now - start)
            _ = seconds
            let wallSeconds =
                Double((ContinuousClock.now - start).components.seconds)
                + Double((ContinuousClock.now - start).components.attoseconds) / 1e18
            _ = wall
            print(
                "[host gap] \(name) @ 800: \(passes) passes, wall "
                    + "\(wallSeconds / Double(passes) * 1000) ms/pass, device "
                    + "\(device / Double(passes) * 1000) ms/pass, host "
                    + "\((wallSeconds - device) / Double(passes) * 1000) ms/pass")
            #expect(device > 0)
        }
    }

    /// Whether folding the normalisation into the super-block q4_K GEMV pays
    /// inside a compiled region. The refusal on the books was priced against
    /// the per-unit kernel; both arms compile in one process through
    /// `MetalKernel.q4KBlockFoldPays` and race pass by pass.
    @Test("whether the q4_K normalisation fold pays with the super-block kernel")
    func q4KFold() async throws {
        for name in [
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
            "SmolLM2-135M-Instruct-Q4_K_M.gguf"
        ] {
            MetalKernel.q4KBlockFoldPays.withLock { $0 = true }
            guard let folded = try await compile(model: name, context: 800) else {
                MetalKernel.q4KBlockFoldPays.withLock { $0 = false }
                continue
            }
            MetalKernel.q4KBlockFoldPays.withLock { $0 = false }
            defer { MetalKernel.q4KBlockFoldPays.withLock { $0 = false } }
            guard let unfolded = try await compile(model: name, context: 800) else { continue }
            let raced = try MetalCompiledGraph.race(
                [
                    (folded.region, folded.cache), (unfolded.region, unfolded.cache)
                ], passes: 21)
            print(
                "[q4K fold] \(name) @ 800: "
                    + "folded \(raced[0] * 1000) ms "
                    + "(\(folded.region.program.steps.count) steps, "
                    + "\(folded.region.program.groups.count) groups) | "
                    + "unfolded \(raced[1] * 1000) ms "
                    + "(\(unfolded.region.program.steps.count) steps, "
                    + "\(unfolded.region.program.groups.count) groups) | "
                    + "\(raced[1] / raced[0])x")
            #expect(raced[0] > 0)
        }
    }

    /// Whether any of the four group orderings the prober knows is faster for
    /// the model still losing its decode cell.
    @Test("group orderings on the losing model")
    func qwenOrderings() async throws {
        guard
            let built = try await compile(
                model: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", context: 800)
        else { return }
        let orderings = MetalCompiledGraph.Ordering.allCases
        let raced = try built.region.raceOrderings(orderings, cache: built.cache)
        _ = orderings
        print(
            "[orderings] Qwen2.5-1.5B @ 800: "
                + zip(orderings, raced)
                .map {
                    "\($0): \($1.seconds * 1000) ms in \($1.groups) groups"
                }
                .joined(separator: " | "))
        #expect(!raced.isEmpty)
    }

    /// Where a decode region's device time goes, one ablation per category —
    /// with the whole and the ablation raced in the same alternated passes,
    /// because this instrument's first form probed them sequentially and
    /// reported a 1.1 ms sampling share for a region that contains no
    /// sampling steps at all: the machine drifted more between two probes
    /// than most categories cost. Minima over interleaved passes, like every
    /// other race here. An instrument, not an assertion.
    @Test("where a decode region's device time goes")
    func regionShares() async throws {
        for name in [
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
            "mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf", "SmolLM2-135M-Instruct-Q8_0.gguf"
        ] {
            guard let built = try await compile(model: name, context: 800) else { continue }
            let region = built.region
            let steps = region.program.steps
            let present = MetalGraphStep.Category.allCases.filter { category in
                steps.contains { $0.category == category }
            }
            var whole = Double.infinity
            var without = [MetalGraphStep.Category: Double](
                uniqueKeysWithValues: present.map { ($0, Double.infinity) })
            for pass in 0 ..< 9 {
                let all = try region.probeDeviceSeconds(
                    omitting: [], cache: built.cache, iterations: 1)
                if pass >= 2 { whole = Swift.min(whole, all) }
                for category in present {
                    let ablated = try region.probeDeviceSeconds(
                        omitting: [category], cache: built.cache, iterations: 1)
                    if pass >= 2 {
                        without[category] = Swift.min(without[category]!, ablated)
                    }
                }
            }
            #expect(whole > 0, "\(name): the region reported no device time")
            var lines = ["[shares] \(name) @ 800: whole \(whole * 1000) ms"]
            for category in present {
                let count = steps.lazy.filter { $0.category == category }.count
                lines.append(
                    "  \(category.rawValue): \((whole - without[category]!) * 1000) ms "
                        + "over \(count) steps")
            }
            print(lines.joined(separator: "\n"))
        }
    }
}
