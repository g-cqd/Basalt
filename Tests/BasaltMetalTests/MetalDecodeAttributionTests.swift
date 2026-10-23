import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Where a *decode step's* device time actually goes.
///
/// ``MetalPrefillAttributionTests`` asks this of a prompt chunk, where the
/// answer is a GEMM's instruction rate. At one position the question is a
/// different one and the answer turns out to be too. A decode step is supposed
/// to be a memory-bandwidth problem — every weight read once, nothing reused —
/// and the arithmetic says the projections should be nearly all of it. Measured
/// against `GPURoof`, they are not:
///
/// * a bare read of a SmolLM2 Q4_0 decode step's 90 MB, at the region's own
///   grids, one dispatch per projection, reaches **55.2 GB/s** with no barriers
///   and **40.3** with one between every dispatch;
/// * the engine's own GEMV kernels over the same cold bytes reach **43.4** and
///   **35.3**;
/// * the whole region measures **19.1**.
///
/// So the projections cost about 2.55 ms of a 4.78 ms step and *something else*
/// costs the other 2.2. This suite says what.
///
/// **Two probes, and the difference between them is the barriers.**
/// ``MetalCompiledGraph/probeDeviceSeconds(omitting:cache:iterations:regrouping:)``
/// with `regrouping: false` keeps the region's own group boundaries, so a
/// category's share is priced with every barrier still in place; with
/// `regrouping: true` the survivors are re-cut, which is what a fold that
/// removed the category would actually leave. Running both over the empty
/// omission set prices nothing but the cut itself.
///
/// Skipped, not failed, when the checkpoint is absent.
@Suite("Decode device-time attribution", .measurementOnly)
struct MetalDecodeAttributionTests {
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// Attribution for one checkpoint, or `nil` when it is not on this machine.
    ///
    /// - Complexity: one compile, one execution, and two probes per category.
    private func attribute(model name: String, context: Int) async throws -> String? {
        let url = Self.models.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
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
        guard let decoder = prepared.model.compiledDecoder else {
            return "\(name): no compiled decoder — \(prepared.declined ?? "no reason")"
        }
        guard let compiled = decoder.compiled as? MetalCompiledGraph else {
            return "\(name): the decoder did not compile onto Metal"
        }

        // A run of real steps first, so every probe below attends over a
        // plausible ring length and multiplies activations of realistic
        // magnitude rather than the zeroes a fresh buffer carries. The ring
        // length is the point of the sweep: everything but the attention
        // reduction costs the same at 64 positions and at 800, so the share it
        // takes is the one number here that moves with the prompt.
        for position in 0 ..< context {
            _ = try decoder.logits(
                token: position % architecture.vocabularySize, position: position, cache: cache)
        }

        let iterations = 16
        let whole = try compiled.probeDeviceSeconds(
            omitting: [], cache: cache, iterations: iterations)
        let flat = try compiled.probeDeviceSeconds(
            omitting: [], cache: cache, iterations: iterations, regrouping: true)
        var lines = [
            "\(name) @ \(context) positions: \(compiled.stepCount) launches in "
                + "\(compiled.barrierCount + 1) groups, "
                + "whole step \(Self.milliseconds(whole)) ms "
                + "(regrouped: \(Self.milliseconds(flat)) ms)"
        ]
        var accounted = 0.0
        for category in MetalGraphStep.Category.allCases {
            let count = compiled.program.steps.count { $0.category == category }
            guard count > 0 else { continue }
            let held = try? compiled.probeDeviceSeconds(
                omitting: [category], cache: cache, iterations: iterations)
            let recut = try? compiled.probeDeviceSeconds(
                omitting: [category], cache: cache, iterations: iterations, regrouping: true)
            guard let held, let recut else {
                lines.append("  \(category.rawValue): refused")
                continue
            }
            accounted += whole - held
            lines.append(
                Self.row(category.rawValue, count, whole - held, flat - recut, of: whole))
        }
        lines.append(Self.row("unaccounted", nil, whole - accounted, nil, of: whole))
        return lines.joined(separator: "\n")
    }

    /// - Complexity: O(1).
    private static func row(
        _ label: String, _ count: Int?, _ share: Double, _ folded: Double?, of whole: Double
    ) -> String {
        let launches = count.map { "\($0)" } ?? "-"
        let percent = whole > 0 ? rounded(share / whole * 100, places: 1) : "0"
        let fold = folded.map { "  fold saves " + milliseconds($0) + " ms" } ?? ""
        return "  " + pad(label, 14) + pad(launches, 5) + " launches  "
            + pad(percent + "%", 8) + pad(milliseconds(share) + " ms", 11) + fold
    }

    /// - Complexity: O(*width*).
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    /// - Complexity: O(1).
    private static func milliseconds(_ seconds: Double) -> String {
        rounded(seconds * 1e3, places: 3)
    }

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

    @Test("where a decode step's device time goes")
    func attribution() async throws {
        var reported = false
        // `mlx-qwen` is the same architecture as `qwen2.5-0.5b-instruct-q8_0`
        // at a quarter of the bits, and it is here because it is the row the
        // three-engine table loses: the projections having reached the read
        // roof, whatever is left is what the remaining gap to mlx-lm is made
        // of, and this is the only instrument that says which category it is.
        for name in try MetalFixtures.present([
            "SmolLM2-135M-Instruct-Q4_0.gguf", "SmolLM2-135M-Instruct-Q4_K_M.gguf",
            "SmolLM2-135M-Instruct-Q8_0.gguf", "SmolLM2-135M-Instruct-f16.gguf",
            "qwen2.5-0.5b-instruct-q8_0.gguf", "mlx-qwen"
        ]) {
            // 64 and 800: the benchmark decodes after a 795-token prompt, and
            // the attention reduction is the only term that knows the difference.
            for context in [64, 800] {
                guard let report = try await attribute(model: name, context: context) else {
                    continue
                }
                reported = true
                print("[decode attribution]\n\(report)")
            }
        }
        if !reported { print("[decode attribution] no checkpoint of the default set is here") }
    }
}
