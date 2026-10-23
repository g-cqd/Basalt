import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Where a prompt chunk's device time actually goes, by removing dispatches
/// rather than kernel bodies.
///
/// **The fifth of prefill nobody had looked at.** A prefill was measured at
/// 173.93 ms on the device, of which the projections accounted for 114.1 and the
/// attention reduction ~23.5 — leaving ~36 ms attributed to nothing. Every pass
/// before this one aimed at the projections, and the arithmetic says that cannot
/// win: perfect staging buys ~13 ms of them, which puts the region's floor at
/// ~160.8 ms against llama.cpp's 157.21. The unattributed fifth is the only line
/// with room in it.
///
/// **The instrument, and the trap it avoids.** See
/// ``MetalCompiledGraph/probeDeviceSeconds(omitting:cache:iterations:)``: the
/// dispatch is removed, not the kernel's body. Emptying a body lets the shader
/// compiler hoist the loads it made dead and hands back the cost of a kernel
/// nobody wrote; not encoding a dispatch leaves the kernel exactly as shipped
/// and stops precisely the work being counted.
///
/// **What it reports, and in what order.** Percentages of the region's own
/// device time first and milliseconds second, because a machine that has been on
/// and off battery within the hour has a trustworthy *ratio* and an untrustworthy
/// *clock*. The clock here is the command buffer's own —
/// `gpuEndTime - gpuStartTime` — which excludes the host encode and the round
/// trip, but not a throttled GPU.
///
/// The shares do not sum to the whole and are not meant to. Each is
/// `whole − without`, so a category that overlaps another's stalls is credited
/// in both, and the remainder line is what no single removal accounts for.
///
/// Skipped, not failed, when the checkpoint is absent: it lives outside the
/// repository and a machine without it should not report a red suite.
@Suite("Prefill device-time attribution", .measurementOnly)
struct MetalPrefillAttributionTests {
    /// Where `bench.py` puts its checkpoints.
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// Positions per region, matching the benchmark's default: the whole prompt
    /// in one chunk, which is one GEMM per projection rather than two.
    static let positions = 795

    /// Attribution for one checkpoint, or `nil` when it is not on this machine.
    ///
    /// - Complexity: one compile, one execution, and one probe per category.
    private func attribute(model name: String) async throws -> String? {
        let url = Self.models.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return nil }

        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let architecture = weights.architecture
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        // Twice the chunk, because the warm-up below commits its 795 positions
        // and every probe then plans another 795 on top without committing —
        // the ring has to hold both for the probes to address the same slots
        // the real execution did.
        let shape = try KeyValueCacheShape(
            architecture: architecture, capacity: 2 * Self.positions + 64,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 32)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let prepared = await model.preparingPrefill(widths: [Self.positions], over: cache)
        guard let region = prepared.model.compiledPrefills[Self.positions] else {
            return "\(name): no compiled region — \(prepared.declined.joined(separator: "; "))"
        }
        guard let compiled = region.compiled as? MetalCompiledGraph else {
            return "\(name): the region did not compile onto Metal"
        }

        // One real execution first, so every probe below runs over activations of
        // realistic magnitude rather than over the zeroes a fresh allocation
        // carries — which is where a denormal would otherwise be manufactured.
        let tokens = (0 ..< Self.positions).map { $0 % architecture.vocabularySize }
        _ = try region.normalisedStates(
            tokens: tokens, positions: Array(0 ..< Self.positions), cache: cache)
        // And then wind the ring back, so a probe plans its append at slot zero
        // exactly as the warm-up did. Left alone, every probe would attend over
        // the warm-up's 795 positions *and* its own — doubling the one term
        // being attributed.
        cache.reset()

        let iterations = 8
        let whole = try compiled.probeDeviceSeconds(
            omitting: [], cache: cache, iterations: iterations)
        var lines = [
            "\(name) @ \(Self.positions) positions: \(compiled.stepCount) launches, "
                + "\(compiled.barrierCount + 1) groups, whole region "
                + "\(Self.milliseconds(whole)) ms"
        ]
        var accounted = 0.0
        for category in MetalGraphStep.Category.allCases {
            let count = compiled.program.steps.count { $0.category == category }
            guard count > 0 else { continue }
            let share: Double
            do {
                share =
                    whole
                    - (try compiled.probeDeviceSeconds(
                        omitting: [category], cache: cache, iterations: iterations))
            } catch {
                // A region with no projections in it feeds the attention kernel
                // whatever the buffers happened to hold, and the driver has been
                // seen to abort the submission. Priced against a baseline that
                // has no attention in it either, which is the same difference
                // with one more term cancelled out of both sides.
                guard let quiet = try? Self.pairedShare(compiled, category, cache, iterations)
                else {
                    lines.append("  \(category.rawValue): refused, twice")
                    continue
                }
                lines.append(Self.row(category.rawValue + "*", count, quiet, of: whole))
                accounted += quiet
                continue
            }
            accounted += share
            lines.append(Self.row(category.rawValue, count, share, of: whole))
        }
        lines.append(Self.row("unaccounted", nil, whole - accounted, of: whole))
        return lines.joined(separator: "\n")
    }

    /// `category`'s cost measured with the attention reduction absent from both
    /// sides of the difference.
    ///
    /// - Complexity: two probes.
    private static func pairedShare(
        _ compiled: MetalCompiledGraph, _ category: MetalGraphStep.Category,
        _ cache: MetalKeyValueCache, _ iterations: Int
    ) throws -> Double {
        let baseline = try compiled.probeDeviceSeconds(
            omitting: [.attention], cache: cache, iterations: iterations)
        let without = try compiled.probeDeviceSeconds(
            omitting: [.attention, category], cache: cache, iterations: iterations)
        return baseline - without
    }

    /// - Complexity: O(1).
    private static func row(_ label: String, _ count: Int?, _ share: Double, of whole: Double)
        -> String
    {
        let launches = count.map { "\($0)" } ?? "-"
        let percent = whole > 0 ? rounded(share / whole * 100, places: 2) : "0"
        return "  " + pad(label, 14) + pad(launches, 5) + " launches  "
            + pad(percent + "%", 9) + pad(milliseconds(share) + " ms", 12)
    }

    /// A fixed-width cell, without `String.padding(toLength:)` — which reaches
    /// for an unsafe pointer this package will not sign for.
    ///
    /// - Complexity: O(*width*).
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width
            ? text : text + String(repeating: " ", count: width - text.count)
    }

    /// - Complexity: O(1).
    private static func milliseconds(_ seconds: Double) -> String {
        rounded(seconds * 1e3, places: 3)
    }

    /// `value` to `places` decimals, formatted without `String(format:)` — same
    /// reason as ``pad(_:_:)``.
    ///
    /// - Complexity: O(1).
    private static func rounded(_ value: Double, places: Int) -> String {
        var scale = 1.0
        for _ in 0 ..< places { scale *= 10 }
        let ticks = Int((value * scale).rounded())
        let sign = ticks < 0 ? "-" : ""
        let magnitude = abs(ticks)
        var fraction = "\(magnitude % Int(scale))"
        while fraction.count < places { fraction = "0" + fraction }
        return "\(sign)\(magnitude / Int(scale)).\(fraction)"
    }

    /// Every checkpoint of the default set that is on this machine.
    @Test("where a prompt chunk's device time goes")
    func attribution() async throws {
        var reported = false
        for name in try MetalFixtures.present([
            "SmolLM2-135M-Instruct-Q4_0.gguf", "SmolLM2-135M-Instruct-Q8_0.gguf",
            "SmolLM2-135M-Instruct-f16.gguf", "Qwen3-0.6B-Q8_0.gguf"
        ]) {
            guard let report = try await attribute(model: name) else { continue }
            reported = true
            print("[attribution]\n\(report)")
        }
        if !reported { print("[attribution] no checkpoint of the default set is on this machine") }
    }
}
