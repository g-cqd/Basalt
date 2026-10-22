import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// What the prefill's projections run at, on the device's own clock.
///
/// **Why this exists beside ``MetalPrefillAttributionTests``.** That suite prices
/// every category of a region against the whole, which is the honest attribution
/// and is also a difference of two large numbers — so a 3% change in the GEMM
/// arrives inside the noise of the terms it was subtracted from. This one keeps
/// only the projections' dispatches and times *them*, which is a small number
/// measured directly and moves when the kernel does. The two answer different
/// questions and both are reported.
///
/// **The shapes are the benchmark's, not a round number.** `bench.py` runs the
/// long prompt at `-ub 512`, so a 795-token prefill is a 512-row chunk and a
/// 283-row chunk, and a tile geometry that suits one need not suit the other.
/// Both widths are compiled and reported separately.
///
/// Skipped, not failed, when the checkpoint is absent: it lives outside the
/// repository and a machine without it should not report a red suite.
@Suite("Prefill GEMM rate")
struct MetalPrefillGEMMRateTests {
    /// Where `bench.py` puts its checkpoints.
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// The two chunks a 795-token prompt makes at the benchmark's `-ub 512`.
    static let widths = [512, 283]

    /// Every category except the projections, which is what a probe omits to
    /// leave the projections behind.
    static let everythingElse = Set(MetalGraphStep.Category.allCases).subtracting([.gemm])

    /// Multiply-accumulates, times two, over every batched projection in
    /// `program`.
    ///
    /// - Complexity: O(*steps*).
    private static func flops(of program: MetalGraphProgram) -> Double {
        var total = 0.0
        for step in program.steps {
            guard case .gemm(let parameters, _) = step.payload else { continue }
            total +=
                2 * Double(parameters.rows) * Double(parameters.columns)
                * Double(parameters.inner)
        }
        return total
    }

    /// One checkpoint at one chunk width, or `nil` when it is not on this machine.
    ///
    /// - Complexity: one compile, one execution, and three probes.
    private func rate(model name: String, positions: Int) async throws -> String? {
        let url = Self.models.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let backend = MetalFixtures.backend() else { return nil }

        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let architecture = weights.architecture
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        // Twice the chunk, for the reason `MetalPrefillAttributionTests` gives:
        // the warm-up commits its positions and every probe then plans another
        // set on top without committing.
        let shape = try KeyValueCacheShape(
            architecture: architecture, capacity: 2 * positions + 64,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 32)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let prepared = await model.preparingPrefill(widths: [positions], over: cache)
        guard let region = prepared.model.compiledPrefills[positions],
            let compiled = region.compiled as? MetalCompiledGraph
        else { return "\(name) @ \(positions): no compiled region on Metal" }

        let tokens = (0 ..< positions).map { $0 % architecture.vocabularySize }
        _ = try region.normalisedStates(
            tokens: tokens, positions: Array(0 ..< positions), cache: cache)
        cache.reset()

        let iterations = 12
        let alone = try compiled.probeDeviceSeconds(
            omitting: Self.everythingElse, cache: cache, iterations: iterations)
        let whole = try compiled.probeDeviceSeconds(
            omitting: [], cache: cache, iterations: iterations)
        let without = try compiled.probeDeviceSeconds(
            omitting: [.gemm], cache: cache, iterations: iterations)
        let work = Self.flops(of: compiled.program)
        let count = compiled.program.steps.count { $0.category == .gemm }
        var line =
            "  \(Self.pad("\(positions) rows", 10))\(Self.pad("\(count) gemms", 11))"
            + "alone \(Self.pad(Self.milliseconds(alone) + " ms", 11))"
            + "\(Self.pad(Self.rounded(work / alone / 1e9, places: 1) + " GFLOP/s", 17))"
            + "share \(Self.pad(Self.milliseconds(whole - without) + " ms", 11))"
            + "whole \(Self.milliseconds(whole)) ms"
        // What the other 20-odd per cent is, so that a pass aimed at the GEMM
        // can see when it has stopped being the largest line.
        for category in MetalGraphStep.Category.allCases where category != .gemm {
            guard compiled.program.steps.contains(where: { $0.category == category }) else {
                continue
            }
            guard
                let quiet = try? compiled.probeDeviceSeconds(
                    omitting: Self.everythingElse.subtracting([category]), cache: cache,
                    iterations: iterations)
            else { continue }
            line +=
                "\n    " + Self.pad("+ " + category.rawValue, 18)
                + Self.pad(Self.milliseconds(quiet - alone) + " ms", 11) + "beside the gemms"
        }
        return line
    }

    /// - Complexity: O(*width*).
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    /// - Complexity: O(1).
    private static func milliseconds(_ seconds: Double) -> String {
        rounded(seconds * 1e3, places: 3)
    }

    /// `value` to `places` decimals, without `String(format:)` — which reaches
    /// for an unsafe pointer this package will not sign for.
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

    /// The rate at both chunk widths of the prompt the benchmark runs.
    @Test func `what the prefill projections run at`() async throws {
        // One checkpoint is enough: a batched projection reads fp16 weights
        // whatever the file held, because `MetalGraphBuilder` unpacks a
        // quantised matrix once at compile time. Every SmolLM2 cell therefore
        // runs byte-identical GEMM dispatches.
        let name = "SmolLM2-135M-Instruct-Q4_K_M.gguf"
        var lines: [String] = []
        for positions in Self.widths {
            guard let line = try await rate(model: name, positions: positions) else { continue }
            lines.append(line)
        }
        guard !lines.isEmpty else {
            print("[gemm-rate] \(name) is not on this machine")
            return
        }
        print("[gemm-rate] \(name)\n" + lines.joined(separator: "\n"))
    }
}
