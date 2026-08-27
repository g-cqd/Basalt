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
///
/// ### The ten levels of a block, and what stops each of them merging
///
/// **This is the map, and it is the deliverable even where the answer is no.**
/// `mlx-qwen` at 800 cached positions is 338 launches in 242 groups: ten groups
/// per block over twenty-four blocks, plus a normalisation and the head. Written
/// out with what each is, whether it can merge upwards, and the price of the
/// boundary that follows it as ``boundaryClasses()`` measures it:
///
/// | # | the level | merges up? | what stops it | boundary |
/// |---|-----------|-----------|---------------|----------|
/// | 1 | `rms_norm` of the residual | into 2 | nothing structural. ``MetalGraphFusion/Fold/Kind/normalisedProjection`` is exactly this fold and it is **declined by measurement** on MLX four-bit: the twin's prologue competes for issue slots and the region measures 0.887×. See ``MetalKernel/normalisingFoldPays``. | 3.2–4.2 µs |
/// | 2 | q, k, v projections | — | they read level 1 | 2.6–2.8 µs |
/// | 3 | *the three bias adds* | **merged** | was one whole level; now ``MetalGraphFusion/Fold/Kind/biasedProjection`` | gone |
/// | 4 | query rotation + cache append | no | reads the projections of level 2. The key rotation is already inside the append (``MetalGraphFusion/Fold/Kind/rotatedAppend``); folding the *query* rotation into level 2 or into level 5 would empty this group only if the append moved too, and the append cannot — it writes the cache planes level 5 reads. | ~0 |
/// | 5 | attention split | no | **structural.** The append must be complete before any threadgroup reads the plane it wrote, and a dispatch boundary is the only global barrier this hardware has. | 5.7–6.0 µs |
/// | 6 | attention combine | no | **structural.** The split's chunks are written by different threadgroups and reduced across them. | 5.7–6.0 µs |
/// | 7 | output projection + residual | no | reads level 6; already absorbs the residual add | 3.4–4.0 µs |
/// | 8 | `rms_norm` of the residual | into 9 | the same declined fold as level 1 | 3.2–4.2 µs |
/// | 9 | gate and up projections | — | they read level 8 | 1.6–2.3 µs |
/// | 10 | `silu(gate) · up` | into 9 | ``MetalGraphFusion/gatedProjectionFold(at:of:readers:spoken:)`` spells it and **declines it at one position**: it makes the up projection read the gate projection, which converts two co-dispatched launches into a chain. The boundary it would remove prices at **zero**, so the trade is a launch for a barrier that costs nothing. | ~0 |
/// | 11 | down projection + residual | no | reads level 10; already absorbs the residual add | 3.4–4.0 µs |
///
/// **Two of the seven boundary classes price at zero** — after the append and
/// after the gated elementwise — which is the direct evidence that the two folds
/// still on the table there are correctly declined. Three are structural: the
/// two attention edges and the cache write that precedes them. The two
/// normalisations are the only levels a fold could still take, they are worth
/// about 4 µs apiece, and taking them costs 11% of the region on this packing.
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

    /// What each *kind* of boundary in a block is worth, by dropping every
    /// instance of it at once.
    ///
    /// **The deliverable is which levels are worth attacking**, and the mean
    /// boundary cost cannot say. A block is ten groups and they are wildly
    /// unequal — a lone normalisation of one threadgroup, two projections of a
    /// hundred and fifty-two — so the barrier after each of them drains a
    /// different amount of machine. A fold aimed at the wrong one buys a
    /// fraction of what `(scoped − none) / boundaries` promises, which is what
    /// the bias fold found the expensive way.
    ///
    /// Boundaries are classed by what the group *before* them holds, because
    /// that is what a barrier drains. Two groups of the same signature in one
    /// block — the two lone normalisations, the two lone projections, the split
    /// and the combine — are one class here, which is a loss of resolution
    /// bought deliberately: the effect at 24 instances is already near the noise
    /// floor and halving it would put it under.
    private func boundaryPrices(model name: String, context: Int) async throws -> String? {
        guard let (compiled, cache) = try await compile(model: name, context: context) else {
            return nil
        }
        let program = compiled.program
        let groups = program.groups
        // The signature of the group a boundary follows: what it launches and
        // how wide. The last group has no boundary after it.
        func signature(_ group: Range<Int>) -> String {
            let kinds = group.map { program.steps[$0].category.rawValue }.sorted()
            var counted: [String] = []
            for kind in kinds {
                if counted.last?.hasSuffix(kind) == true { continue }
                let repeats = kinds.filter { $0 == kind }.count
                counted.append(repeats == 1 ? kind : "\(repeats)x\(kind)")
            }
            return counted.joined(separator: "+")
        }
        var classes: [String: (positions: Set<Int>, threadgroups: Int)] = [:]
        for (position, group) in groups.enumerated() where position + 1 < groups.count {
            let width = group.reduce(0) {
                $0 + program.steps[$1].threadgroups.width * program.steps[$1].threadgroups.height
            }
            var entry = classes[signature(group)] ?? ([], 0)
            entry.positions.insert(position)
            entry.threadgroups += width
            classes[signature(group)] = entry
        }
        // Largest class first, so the arms that can move the clock are read
        // before the ones that cannot.
        let names = classes.keys.sorted { (classes[$0]?.positions.count ?? 0)
            > (classes[$1]?.positions.count ?? 0) }
        let arms: [Set<Int>] = [[]] + names.map { classes[$0]?.positions ?? [] }
            + [Set(0..<Swift.max(groups.count - 1, 0))]
        let repeats = 8
        let raced = try compiled.raceBoundaries(
            dropping: arms, cache: cache, passes: 21, repeats: repeats)
        let control = raced[0]
        // Per region, so the figures read against everything else this suite
        // prints; the microseconds below are already per boundary per region.
        func each(_ arm: Int, _ instances: Int) -> String {
            Self.rounded(
                (control - raced[arm]) * 1e6 / Double(instances * repeats), 2)
        }
        var lines = [
            "\(name) @ \(context): what each class of boundary is worth, dropped together "
                + "(\(repeats) regions a submission)",
            "  all barriers held          \(Self.ms(control / Double(repeats))) ms a region   "
                + "(\(groups.count - 1) boundaries)",
        ]
        for (index, key) in names.enumerated() {
            guard let entry = classes[key] else { continue }
            let held = Self.pad(Self.ms(raced[index + 1] / Double(repeats)) + " ms", 12)
            let saved = Self.pad(
                Self.ms((control - raced[index + 1]) / Double(repeats)) + " ms saved", 18)
            lines.append(
                "  \(Self.pad("after " + key, 27))\(held)\(saved)"
                    + "\(Self.pad("\(entry.positions.count) dropped", 14))"
                    + "\(each(index + 1, entry.positions.count)) us each, "
                    + "after \(entry.threadgroups / entry.positions.count) threadgroups")
        }
        let last = raced.count - 1
        let held = Self.pad(Self.ms(raced[last] / Double(repeats)) + " ms", 12)
        let saved = Self.pad(
            Self.ms((control - raced[last]) / Double(repeats)) + " ms saved", 18)
        lines.append(
            "  every barrier dropped      \(held)\(saved)"
                + "\(Self.pad("\(groups.count - 1) dropped", 14))"
                + "\(each(last, groups.count - 1)) us each")
        return lines.joined(separator: "\n")
    }

    @Test("which of a block's boundaries the schedule term is actually in")
    func boundaryClasses() async throws {
        for name in ["mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf"] {
            guard let report = try await boundaryPrices(model: name, context: 800) else { continue }
            print("[boundary classes]\n\(report)")
        }
    }

    /// The region's time as the boundaries are thinned, one in `k` kept.
    ///
    /// **The ceiling on any fusion that spans levels, and it is measured rather
    /// than argued.** A kernel that computed a whole block would remove nine of
    /// the ten boundaries inside it; one in ten kept is that region, given credit
    /// for perfect overlap between everything the fusion swallowed and charged
    /// nothing for the threadgroup memory, the registers or the global
    /// synchronisation a real one would need. So whatever this says at `k = 10`
    /// is *more* than a block megakernel could win, and if that is small the
    /// question is closed without writing one.
    ///
    /// The sweep is here rather than a single point because the shape matters:
    /// if the curve is linear in the boundaries removed then the schedule term
    /// really is a per-boundary tax and any fold pays its share, and if it is
    /// convex then most of the 20% lives in overlap between dispatches that no
    /// legal schedule may overlap at all.
    private func thinning(model name: String, context: Int) async throws -> String? {
        guard let (compiled, cache) = try await compile(model: name, context: context) else {
            return nil
        }
        let boundaries = Swift.max(compiled.program.groups.count - 1, 1)
        let steps = [1, 2, 3, 5, 10, 20, boundaries]
        // Keep every `k`-th boundary and drop the rest.
        let arms = steps.map { k in
            Set((0..<boundaries).filter { ($0 + 1) % k != 0 })
        }
        let repeats = 8
        let raced = try compiled.raceBoundaries(
            dropping: arms, cache: cache, passes: 21, repeats: repeats)
        let control = raced[0]
        var lines = [
            "\(name) @ \(context): the region as its \(boundaries) boundaries are thinned",
            "  kept  boundaries  ms a region   saved     % of shipping",
        ]
        for (index, k) in steps.enumerated() {
            let kept = (0..<boundaries).filter { ($0 + 1) % k == 0 }.count
            let seconds = raced[index] / Double(repeats)
            let saved = (control - raced[index]) / Double(repeats)
            lines.append(
                "  \(Self.pad("1/\(k)", 6))\(Self.pad("\(kept)", 12))"
                    + "\(Self.pad(Self.ms(seconds) + " ms", 14))"
                    + "\(Self.pad(Self.ms(saved) + " ms", 10))"
                    + "\(Self.rounded(saved / control * Double(repeats) * 100, 1))%")
        }
        return lines.joined(separator: "\n")
    }

    @Test("what any fusion spanning whole levels could win, before it is written")
    func boundaryThinning() async throws {
        for name in ["mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf"] {
            guard let report = try await thinning(model: name, context: 800) else { continue }
            print("[boundary thinning]\n\(report)")
        }
    }

    /// The chunk count, priced by what the *region* pays rather than what the
    /// split kernel does.
    ///
    /// **The old sweep charged the combine to neither arm.** It read the
    /// reduction's share against the split's own grid and concluded eight, which
    /// is the best split — and the split is not the unit. A chunk count also
    /// fixes how many records the combine walks serially in nine threadgroups. So
    /// this prints, per arm, the three terms that actually trade:
    ///
    /// * **split + combine**, the dispatches alone with every barrier still
    ///   standing — `whole` minus the region with the reduction's launches
    ///   omitted at its own boundaries;
    /// * **+ boundary**, the same removal with the survivors re-cut, which also
    ///   credits the barriers those launches were forcing. The difference
    ///   between the two columns *is* the boundary term;
    /// * the whole region, one build per count submitted alternately, which is
    ///   the only number that decides anything.
    ///
    /// **The one-chunk arm here is not the one-chunk arm that was measured.**
    /// Reducing a single record is dividing by it, so a variant that normalised
    /// in the split's own epilogue needed no combine and no barrier — 314
    /// launches in 218 groups against 338 in 242, a whole level off every block.
    /// It lost by 28% at 800 positions and was reverted; see
    /// ``AttentionParams/chunks``. What one chunk costs *here* is that arm plus
    /// the combine it no longer had, so the column below understates it, and it
    /// still loses.
    private func chunkTrade(model name: String, context: Int, counts: [Int]) async throws
        -> String?
    {
        var arms: [(region: MetalCompiledGraph, cache: MetalKeyValueCache)] = []
        var shares: [(dispatches: Double, folded: Double, whole: Double)] = []
        // The count the rule would pick, recovered from the region it builds
        // rather than restated here — a sweep that hard-coded the answer would
        // stop being able to disagree with it.
        AttentionParams.forcedChunks.withLock { $0 = nil }
        guard let shipped = try await compile(model: name, context: context) else { return nil }
        let shipping = shipped.compiled.program.steps.lazy
            .compactMap { step -> Int? in
                guard case .attention(let p) = step.payload, step.kernel.isSplitReduction
                else { return nil }
                return Int(p.chunkCount)
            }
            .first ?? 1
        for count in counts {
            AttentionParams.forcedChunks.withLock { $0 = count }
            guard let built = try await compile(model: name, context: context) else { return nil }
            arms.append((region: built.compiled, cache: built.cache))
        }
        AttentionParams.forcedChunks.withLock { $0 = nil }
        for arm in arms {
            let whole = try arm.region.probeDeviceSeconds(
                omitting: [], cache: arm.cache, iterations: 16)
            let held = try arm.region.probeDeviceSeconds(
                omitting: [.attention], cache: arm.cache, iterations: 16)
            let flat = try arm.region.probeDeviceSeconds(
                omitting: [], cache: arm.cache, iterations: 16, regrouping: true)
            let recut = try arm.region.probeDeviceSeconds(
                omitting: [.attention], cache: arm.cache, iterations: 16, regrouping: true)
            shares.append((whole - held, flat - recut, whole))
        }
        // Forty-one passes for the reason ``biasTrade`` takes them: the arms
        // differ by a few percent and nine passes of this machine spread wider
        // than that.
        let raced = try MetalCompiledGraph.race(arms, passes: 41)
        // Ratios against the count this engine ships, so a reader sees what
        // moving off it would cost rather than a ratio against the sweep's edge.
        let reference = counts.firstIndex(of: shipping).map { raced[$0] } ?? raced[0]
        let heads = shipped.compiled.program.steps.lazy
            .compactMap { step -> Int? in
                guard case .attention(let p) = step.payload else { return nil }
                return Int(p.headCount)
            }
            .first ?? 0
        var lines = [
            "\(name) @ \(context): the chunk count, priced as split + combine + boundary",
            "  \(heads) query heads, so the rule picks \(shipping) — a grid of "
                + "\(heads * shipping) threadgroups",
            "  chunks  launches  groups   split+combine   +boundary   region      vs \(shipping)",
        ]
        for (index, count) in counts.enumerated() {
            let program = arms[index].region.program
            lines.append(
                "  \(Self.pad("\(count)", 8))\(Self.pad("\(program.steps.count)", 10))"
                    + "\(Self.pad("\(program.groups.count)", 9))"
                    + "\(Self.pad(Self.ms(shares[index].dispatches) + " ms", 16))"
                    + "\(Self.pad(Self.ms(shares[index].folded) + " ms", 12))"
                    + "\(Self.pad(Self.ms(raced[index]) + " ms", 12))"
                    + "\(Self.rounded(reference / raced[index], 4))x"
                    + (count == shipping ? "   <- shipping" : ""))
        }
        return lines.joined(separator: "\n")
    }

    @Test("the chunk rule picks the grid the sweep measured, at every width in the set")
    func chunkRuleMatchesTheSweep() {
        // One chunk at every width, since the registered split kernel: the
        // retaken sweep at 800 cached positions reads 1.0114x to 1.1255x in one
        // chunk's favour across the five checkpoints, so a rule that still
        // split would pick a row the sweep measured as losing. The band rule
        // this replaced — 8 at nine heads, 4 at fourteen and sixteen — and both
        // sweeps are documented on ``AttentionParams/threadgroupTarget``.
        for heads in [9, 14, 16] {
            #expect(AttentionParams.chunks(forQueryHeads: heads) == 1)
        }
        // Degenerate widths still produce a legal grid.
        #expect(AttentionParams.chunks(forQueryHeads: 0) == 1)
        #expect(AttentionParams.chunks(forQueryHeads: 128) == 1)
        #expect(AttentionParams.chunks(forQueryHeads: 1) == 1)
        // The sweep's own override wins over the rule, never returns zero, and
        // is clamped to the combine's fixed weight table.
        AttentionParams.forcedChunks.withLock { $0 = 3 }
        #expect(AttentionParams.chunks(forQueryHeads: 9) == 3)
        AttentionParams.forcedChunks.withLock { $0 = 0 }
        #expect(AttentionParams.chunks(forQueryHeads: 9) == 1)
        AttentionParams.forcedChunks.withLock { $0 = 32 }
        #expect(AttentionParams.chunks(forQueryHeads: 9) == AttentionParams.mostChunks)
        AttentionParams.forcedChunks.withLock { $0 = nil }
        #expect(AttentionParams.chunks(forQueryHeads: 9) == 1)
    }

    @Test("what the attention chunk count costs the region, combine and barrier included")
    func attentionChunkTrade() async throws {
        // Both ends of the sweep the old constant was chosen across. The
        // benchmark decodes after a 795-token prompt, so 800 is the operating
        // point; 64 is where the old note said eight was wrong by half a
        // millisecond, and a constant that wins one and loses the other is not a
        // constant.
        // Every shape in the comparison set whose decode this constant reaches,
        // because it is one constant: SmolLM2 is thirty blocks of nine query
        // heads against Qwen's twenty-four of fourteen, and the reduction is a
        // third of its step rather than a fifth.
        for context in [64, 800] {
            for name in [
                "mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf",
                "SmolLM2-135M-Instruct-Q5_K_M.gguf", "SmolLM2-135M-Instruct-Q4_0.gguf",
                "Qwen3-0.6B-Q8_0.gguf",
            ] {
                guard
                    let report = try await chunkTrade(
                        model: name, context: context, counts: [1, 2, 4, 8, 16])
                else { continue }
                print("[chunk trade]\n\(report)")
            }
        }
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
