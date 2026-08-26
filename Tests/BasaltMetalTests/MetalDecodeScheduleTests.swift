import BasaltBackends
import BasaltFormats
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// What a decode step's *schedule* costs, as distinct from what its kernels do.
///
/// ``MetalDecodeAttributionTests`` prices categories; this prices **groups**,
/// because a group is what a barrier separates and the barrier is what the
/// kernels have run out of excuses for. The MLX projections reach 62.6 GB/s
/// measured alone and the region containing them achieves 31.7, so about a
/// third of a decode step is neither arithmetic nor bandwidth. This suite says
/// which groups it is in and what the floor would be without it.
///
/// **Three numbers, and the third one is new.**
///
/// * the region as it ships — every group, one `memoryBarrier` between each;
/// * the sum of every group measured *alone*, which is the same dispatches with
///   the same ramp but with the command buffer's own cost removed from each;
/// * the same dispatches with **no barrier at all**, which computes nonsense and
///   is the only way this part will say what perfect overlap would cost. See
///   ``MetalCompiledGraph/probeDeviceSeconds(omitting:cache:iterations:regrouping:barriers:)``.
///
/// Skipped, not failed, when the checkpoint is absent.
@Suite("Decode schedule census")
struct MetalDecodeScheduleTests {
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// One compiled decode region, warmed over `context` positions.
    private func compile(
        model name: String, context: Int
    ) async throws -> (compiled: MetalCompiledGraph, cache: MetalKeyValueCache)? {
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
        for position in 0..<context {
            _ = try decoder.logits(
                token: position % architecture.vocabularySize, position: position, cache: cache)
        }
        return (compiled, cache)
    }

    /// The group census for one checkpoint, or `nil` when it is not here.
    private func census(model name: String, context: Int) async throws -> String? {
        guard let (compiled, cache) = try await compile(model: name, context: context) else {
            return nil
        }
        let program = compiled.program
        let groups = program.groups
        let raced = try compiled.raceOrderings(
            MetalCompiledGraph.Ordering.allCases, cache: cache)
        let whole = raced[0].seconds
        let flat = raced[2].seconds
        let empty = try compiled.probeEmptySeconds()

        var alone: [Double] = []
        for group in groups {
            let seconds = try compiled.probeStepsSeconds(group, cache: cache, iterations: 6)
            alone.append(Swift.max(seconds - empty, 0))
        }
        let sumAlone = alone.reduce(0, +)

        var lines = [
            "\(name) @ \(context): \(program.steps.count) launches in \(groups.count) groups, "
                + "L/G \(Self.rounded(Double(program.steps.count) / Double(groups.count), 3))",
        ]
        for (index, ordering) in MetalCompiledGraph.Ordering.allCases.enumerated() {
            lines.append(
                "  ordering \(Self.pad(ordering.rawValue, 11))"
                    + "\(Self.pad("\(raced[index].groups) groups", 12))"
                    + "\(Self.ms(raced[index].seconds)) ms"
                    + (index == 0
                        ? "   (what ships)"
                        : "   \(Self.rounded(raced[index].seconds / whole * 100, 1))% of it, "
                            + "\(Self.ms(raced[index].seconds - whole)) ms"))
        }
        lines.append(contentsOf: [
            "  the schedule costs \(Self.ms(whole - flat)) ms over \(groups.count - 1) "
                + "boundaries — \(Self.rounded((whole - flat) * 1e6 / Double(groups.count - 1), 2)) "
                + "us each",
            "  every group alone, summed    \(Self.ms(sumAlone)) ms "
                + "(\(Self.rounded(sumAlone / whole * 100, 1))% of the region)",
            "  empty submission             \(Self.ms(empty)) ms, subtracted from each group",
        ])

        // **The ramp, read off the region rather than off a benchmark.** Every
        // group holding exactly one projection is the same kernel over a
        // different row count, measured alone — so a straight line through
        // (bytes, seconds) has the streaming rate as its slope and *the fixed
        // cost of starting a dispatch on an empty machine* as its intercept.
        // That intercept is the quantity the whole schedule question is about.
        var samples: [(bytes: Double, seconds: Double)] = []
        for (index, group) in groups.enumerated() where group.count == 1 {
            guard case .gemv(let params) = program.steps[group.lowerBound].payload else { continue }
            let planes = Double(params.rowCount) * Double(params.groupsPerRow) * 4
            let weight = Double(params.rowCount) * Double(params.rowStride)
            samples.append((weight + (params.groupSize == 64 ? planes : 0), alone[index]))
        }
        if let fit = Self.line(through: samples) {
            lines.append(
                "  \(samples.count) single-projection groups fit "
                    + "t = \(Self.rounded(fit.intercept * 1e6, 2)) us "
                    + "+ bytes / \(Self.rounded(1 / fit.slope / 1e9, 1)) GB/s"
                    + "   (r2 \(Self.rounded(fit.r2, 4)))")
        }

        // The same groups by shape, because one line through all of them hides
        // the axis that turns out to matter: a projection of 896 rows and one of
        // 151936 rows are the same kernel over the same bytes per row and they
        // do not achieve the same rate.
        var byShape: [String: (count: Int, seconds: Double, bytes: Double, groups: Int)] = [:]
        for (index, group) in groups.enumerated() where group.count == 1 {
            let step = program.steps[group.lowerBound]
            guard case .gemv(let params) = step.payload else { continue }
            let planes = Double(params.rowCount) * Double(params.groupsPerRow) * 4
            let bytes = Double(params.rowCount) * Double(params.rowStride)
                + (params.groupSize == 64 ? planes : 0)
            let key = "\(params.rowCount)x\(params.columns)"
            var entry = byShape[key] ?? (0, 0, 0, step.threadgroups.width)
            entry.count += 1
            entry.seconds += alone[index]
            entry.bytes += bytes
            byShape[key] = entry
        }
        lines.append("  single-projection groups by shape, measured alone:")
        for key in byShape.keys.sorted(by: { (byShape[$0]?.groups ?? 0) < (byShape[$1]?.groups ?? 0) }
        ) {
            guard let entry = byShape[key], entry.seconds > 0 else { continue }
            lines.append(
                "    \(Self.pad(key, 14))\(Self.pad("\(entry.groups) tgs", 10))"
                    + "\(Self.pad("\(entry.count)x", 6))"
                    + "\(Self.pad(Self.ms(entry.seconds / Double(entry.count)) + " ms", 11))"
                    + "\(Self.rounded(entry.bytes / entry.seconds / 1e9, 1)) GB/s")
        }

        // Where the group time is, by the shape of the group rather than by the
        // category of its steps: a group of one small dispatch pays a whole
        // barrier and a whole ramp for whatever it moves.
        var byWidth: [Int: (count: Int, seconds: Double, threadgroups: Int)] = [:]
        for (index, group) in groups.enumerated() {
            let width = group.count
            let tgs = group.reduce(0) { $0 + program.steps[$1].threadgroups.width
                * program.steps[$1].threadgroups.height }
            var entry = byWidth[width] ?? (0, 0, 0)
            entry.count += 1
            entry.seconds += alone[index]
            entry.threadgroups += tgs
            byWidth[width] = entry
        }
        lines.append("  groups by launch count:")
        for width in byWidth.keys.sorted() {
            guard let entry = byWidth[width] else { continue }
            lines.append(
                "    \(Self.pad("\(width) launch\(width == 1 ? "" : "es")", 12))"
                    + "\(Self.pad("\(entry.count) groups", 12))"
                    + "\(Self.pad(Self.ms(entry.seconds) + " ms", 12))"
                    + "\(Self.pad(Self.rounded(entry.seconds / sumAlone * 100, 1) + "%", 8))"
                    + "mean \(entry.threadgroups / entry.count) threadgroups")
        }

        // One block, written out, because the repeating unit is what a
        // reordering has to work with and 265 lines of it is not readable. The
        // slots are here and not only the categories: what separates two
        // launches is a *buffer*, and a census that named only the kernels could
        // not say which buffer it was.
        let start = groups.count / 3
        lines.append("  eleven consecutive groups from the middle of the region:")
        for index in start..<Swift.min(start + 11, groups.count) {
            let group = groups[index]
            lines.append("    g\(Self.pad("\(index)", 5))\(Self.ms(alone[index])) ms")
            for step in group {
                let node = program.steps[step]
                lines.append(
                    "      \(Self.pad(node.category.rawValue, 14))"
                        + "\(Self.pad("\(node.threadgroups.width * node.threadgroups.height) tgs", 10))"
                        + "\(Self.pad("w " + Self.slots(node.writes), 16))"
                        + "r \(Self.slots(node.reads))")
            }
        }
        return lines.joined(separator: "\n")
    }

    /// - Complexity: O(*sources*).
    private static func slots(_ sources: [MetalGraphStep.Source]) -> String {
        sources.map {
            switch $0 {
            case .buffer(let slot): "\(slot)"
            case .cacheKeys: "K"
            case .cacheValues: "V"
            }
        }.joined(separator: ",")
    }

    /// Least squares through `samples`, or `nil` for fewer than two distinct x.
    ///
    /// - Complexity: O(*samples*).
    private static func line(
        through samples: [(bytes: Double, seconds: Double)]
    ) -> (intercept: Double, slope: Double, r2: Double)? {
        let n = Double(samples.count)
        guard n > 1 else { return nil }
        let meanX = samples.reduce(0) { $0 + $1.bytes } / n
        let meanY = samples.reduce(0) { $0 + $1.seconds } / n
        let sxx = samples.reduce(0) { $0 + ($1.bytes - meanX) * ($1.bytes - meanX) }
        let sxy = samples.reduce(0) { $0 + ($1.bytes - meanX) * ($1.seconds - meanY) }
        let syy = samples.reduce(0) { $0 + ($1.seconds - meanY) * ($1.seconds - meanY) }
        guard sxx > 0, syy > 0, sxy > 0 else { return nil }
        let slope = sxy / sxx
        return (meanY - slope * meanX, slope, sxy * sxy / (sxx * syy))
    }

    /// - Complexity: O(*width*).
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    /// - Complexity: O(1).
    private static func ms(_ seconds: Double) -> String { rounded(seconds * 1e3, 3) }

    /// - Complexity: O(1).
    private static func rounded(_ value: Double, _ places: Int) -> String {
        var scale = 1.0
        for _ in 0..<places { scale *= 10 }
        let ticks = Int((value * scale).rounded())
        let sign = ticks < 0 ? "-" : ""
        let magnitude = abs(ticks)
        var fraction = "\(magnitude % Int(scale))"
        while fraction.count < places { fraction = "0" + fraction }
        return "\(sign)\(magnitude / Int(scale)).\(fraction)"
    }

    /// The two builds of one checkpoint, alternated.
    ///
    /// The normalising twin trades bandwidth for launches and the exchange rate
    /// is not knowable from either side alone: `GPURoof`'s `norm` mode says the
    /// twin is 1.28–1.58× slower per byte, and the census says the fold removes
    /// two dispatches and two barriers a block. Only the region can add those up.
    private func foldTrade(model name: String, context: Int) async throws -> String? {
        MetalGraphFusion.replicatesNormalisation.withLock { $0 = true }
        guard let folded = try await compile(model: name, context: context) else { return nil }
        MetalGraphFusion.replicatesNormalisation.withLock { $0 = false }
        defer { MetalGraphFusion.replicatesNormalisation.withLock { $0 = true } }
        guard let apart = try await compile(model: name, context: context) else { return nil }
        let raced = try MetalCompiledGraph.race([
            (folded.compiled, folded.cache), (apart.compiled, apart.cache),
        ])
        return "\(name) @ \(context): the normalisation folded into its readers, or not\n"
            + "  folded     \(Self.pad("\(folded.compiled.stepCount) launches", 15))"
            + "\(Self.pad("\(folded.compiled.barrierCount + 1) groups", 12))"
            + "\(Self.ms(raced[0])) ms\n"
            + "  apart      \(Self.pad("\(apart.compiled.stepCount) launches", 15))"
            + "\(Self.pad("\(apart.compiled.barrierCount + 1) groups", 12))"
            + "\(Self.ms(raced[1])) ms   "
            + "\(Self.rounded(raced[1] / raced[0], 4))x"
    }

    @Test("what the normalising twin costs the region that folded it in")
    func normalisationFold() async throws {
        for name in [
            "SmolLM2-135M-Instruct-Q4_0.gguf", "SmolLM2-135M-Instruct-Q4_K_M.gguf",
            "SmolLM2-135M-Instruct-Q5_K_M.gguf", "SmolLM2-135M-Instruct-Q6_K.gguf",
            "SmolLM2-135M-Instruct-Q8_0.gguf", "SmolLM2-135M-Instruct-f16.gguf",
            "qwen2.5-0.5b-instruct-q8_0.gguf", "Qwen3-0.6B-Q8_0.gguf", "mlx-qwen",
        ] {
            guard let report = try await foldTrade(model: name, context: 800) else { continue }
            print("[fold trade]\n\(report)")
        }
    }

    /// The two builds of one checkpoint, alternated, over whether a projection
    /// adds its own bias.
    ///
    /// **The one fold here whose census win is a whole level rather than a
    /// launch**, so what it is worth cannot be read off either side: the three
    /// bias adds are trivial arithmetic — about ten kilobytes moved against a
    /// block's megabytes — and the group they occupy costs a barrier and a ramp
    /// like any other.
    private func biasTrade(model name: String, context: Int) async throws -> String? {
        MetalGraphFusion.foldsProjectionBias.withLock { $0 = true }
        guard let folded = try await compile(model: name, context: context) else { return nil }
        MetalGraphFusion.foldsProjectionBias.withLock { $0 = false }
        defer { MetalGraphFusion.foldsProjectionBias.withLock { $0 = true } }
        guard let apart = try await compile(model: name, context: context) else { return nil }
        // Nothing to say about a checkpoint with no projection bias, and saying
        // it anyway would print two identical regions as though one were a
        // control.
        guard folded.compiled.stepCount != apart.compiled.stepCount else {
            return "\(name) @ \(context): no projection in this checkpoint carries a bias"
        }
        // **Forty-one passes rather than the nine every other race here takes,
        // and the count is a measurement rather than caution.** The folds this
        // suite has raced before changed a kernel and moved a region by whole
        // percent; this one removes 72 trivial dispatches and 24 boundaries out
        // of 265, and nine passes put it at 1.0032x and then at 1.0223x — a
        // spread five times the effect. A minimum tightens as the square root of
        // the passes only while the floor is being approached, so the honest
        // fix is to take enough of them that both arms reach theirs.
        let raced = try MetalCompiledGraph.race(
            [(folded.compiled, folded.cache), (apart.compiled, apart.cache)], passes: 41)
        return "\(name) @ \(context): the projection bias folded into the GEMV, or not\n"
            + "  folded     \(Self.pad("\(folded.compiled.stepCount) launches", 15))"
            + "\(Self.pad("\(folded.compiled.barrierCount + 1) groups", 12))"
            + "\(Self.ms(raced[0])) ms\n"
            + "  apart      \(Self.pad("\(apart.compiled.stepCount) launches", 15))"
            + "\(Self.pad("\(apart.compiled.barrierCount + 1) groups", 12))"
            + "\(Self.ms(raced[1])) ms   "
            + "\(Self.rounded(raced[1] / raced[0], 4))x"
    }

    @Test("what folding a projection's bias into it is worth to the region")
    func biasFold() async throws {
        // The two checkpoints in the comparison set whose projections carry a
        // bias. Qwen3 dropped them and every llama-shaped checkpoint never had
        // them, so a third entry here would print two identical regions.
        for name in ["mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf"] {
            guard let report = try await biasTrade(model: name, context: 800) else { continue }
            print("[bias trade]\n\(report)")
        }
    }

    @Test("whether four rows a simdgroup still wins inside a compiled region")
    func mlxRowsPerSimdgroup() async throws {
        let name = "mlx-qwen"
        MetalKernel.mlxFourBitRowsPerSimdgroup.withLock { $0 = 4 }
        guard let four = try await compile(model: name, context: 800) else { return }
        MetalKernel.mlxFourBitRowsPerSimdgroup.withLock { $0 = 1 }
        defer { MetalKernel.mlxFourBitRowsPerSimdgroup.withLock { $0 = 4 } }
        guard let one = try await compile(model: name, context: 800) else { return }
        let raced = try MetalCompiledGraph.race([
            (four.compiled, four.cache), (one.compiled, one.cache),
        ])
        print(
            "[rows per simdgroup]\n\(name) @ 800: the MLX four-bit GEMV's geometry, in the region\n"
                + "  four rows  \(Self.ms(raced[0])) ms\n"
                + "  one row    \(Self.ms(raced[1])) ms   "
                + "\(Self.rounded(raced[1] / raced[0], 4))x")
    }

    @Test("what a decode step's groups cost, and what no barriers would cost")
    func schedule() async throws {
        var reported = false
        for name in [
            "mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf", "SmolLM2-135M-Instruct-Q8_0.gguf",
            "SmolLM2-135M-Instruct-Q4_0.gguf", "SmolLM2-135M-Instruct-Q5_K_M.gguf",
        ] {
            guard let report = try await census(model: name, context: 800) else { continue }
            reported = true
            print("[decode schedule]\n\(report)")
        }
        if !reported { print("[decode schedule] no checkpoint of the default set is here") }
    }
}
