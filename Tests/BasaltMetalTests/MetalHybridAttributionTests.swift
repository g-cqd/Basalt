import BasaltBackends
import BasaltFormats
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Where a hybrid decode step's device time goes, kernel by kernel, against what the memory system gives.
///
/// **Not a gate.** Nothing here asserts; it prints a table. It is meaningful only on a quiet machine (the harness for
/// speed claims is `Benchmarks/Comparison/bench.py`, which refuses above a 1-minute load of 2.5), so every number it
/// prints must be quoted with the load it was taken at.
///
/// For each kernel the region launches: the launches, the device time each costs alone (a submission holding only that
/// step, less the cost of an empty submission), the bytes it must move at least once, and the rate those two make.
/// The ceiling is a streaming read the same way (the engine's own fp16 GEMV over a matrix far larger than any cache),
/// so a kernel's ratio to it says how much of the memory system the kernel reaches, and a kernel far below it with
/// few bytes is a kernel bound by latency or by launch cost, not by bandwidth.
///
/// Skipped, not failed, when the checkpoint is absent.
@Suite("Hybrid decode device-time attribution", .serialized)
struct MetalHybridAttributionTests {
    /// Bytes a step must move at least once: what it reads and what it writes, counting each distinct operand once.
    private static func bytes(
        of step: MetalGraphStep, in program: MetalGraphProgram, attentionLength: Int
    ) -> Int {
        let float = MemoryLayout<Float>.stride
        switch step.payload {
            case .gemv(let p):
                return Int(p.rowCount) * Int(p.rowStride) + (Int(p.columns) + Int(p.rowCount)) * float
            case .gemm(let p, _):
                // Weights are the unpacked fp16 copy; activations in and out are fp32.
                return Int(p.columns) * Int(p.inner) * 2
                    + Int(p.rows) * (Int(p.inner) + Int(p.columns)) * float
            case .norm(let p): return 2 * Int(p.rowLength) * Int(p.rowCount) * float
            case .elementwise(let p): return 3 * Int(p.count) * float
            case .rope(let p):
                return 4 * Int(p.tokenCount) * Int(p.headCount) * Int(p.headDimension) * float
            case .partialRope(let p):
                return 4 * Int(p.tokenCount) * Int(p.headCount) * Int(p.headDimension) * float
            case .append(let p):
                return 2 * Int(p.tokenCount) * Int(p.headCount) * Int(p.headDimension) * (float + 2)
            case .attention(let p):
                let plane = Int(p.keyValueHeadCount) * Int(p.headDimension) * attentionLength * 2
                return 2 * plane + 2 * Int(p.tokenCount) * Int(p.headCount) * Int(p.headDimension) * float
            case .convolution(let p):
                let (channels, tokens, width) = (Int(p.channels), Int(p.tokens), Int(p.width))
                return (2 * tokens * channels + channels * width + 2 * (width - 1) * channels) * float
            case .l2Norm(let p):
                return 2 * Int(p.tokens) * Int(p.headCount) * Int(p.headDimension) * float
            case .delta(let p):
                let matrices = Int(p.valueHeadCount) * Int(p.valueHeadDimension) * Int(p.keyHeadDimension)
                let streams =
                    Int(p.tokens)
                    * (2 * Int(p.keyHeadCount) * Int(p.keyHeadDimension)
                        + 2 * Int(p.valueHeadCount) * Int(p.valueHeadDimension)
                        + 2 * Int(p.valueHeadCount))
                return (2 * matrices + streams) * float
            case .split(let p):
                return 2 * Int(p.tokens) * Int(p.headCount) * Int(p.headDimension) * float
            case .argmax, .gather: return 0
        }
    }

    /// Bytes per second of a streaming read: the engine's fp16 GEMV over a matrix of `megabytes`, best of `passes`.
    private func streamingRoof(_ backend: MetalBackend, megabytes: Int = 384, passes: Int = 12) throws -> Double {
        let context = backend.context
        let columns = 8192
        let rows = megabytes * 1_048_576 / (columns * 2)
        guard let matrix = context.emptyBuffer(byteCount: rows * columns * 2),
            let vector = context.emptyBuffer(byteCount: columns * 4),
            let output = context.emptyBuffer(byteCount: rows * 4)
        else { throw HybridKernelHarness.HarnessError.noEncoder }
        unsafe memset(matrix.contents(), 0x3C, rows * columns * 2)
        unsafe memset(vector.contents(), 0, columns * 4)
        var params = GEMVParams(
            columns: UInt32(columns), rowCount: UInt32(rows), rowStride: UInt32(columns * 2),
            weightOffset: 0, unitsPerRow: UInt32(columns), groupSize: 1, groupsPerRow: 0)
        var best = Double.infinity
        for _ in 0 ..< passes {
            guard let commands = context.queue.makeCommandBuffer(),
                let encoder = commands.makeComputeCommandEncoder()
            else { throw HybridKernelHarness.HarnessError.noEncoder }
            encoder.setComputePipelineState(context.pipeline(.gemvFloat16))
            encoder.setBuffer(matrix, offset: 0, index: 0)
            encoder.setBuffer(vector, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            unsafe encoder.setBytes(&params, length: MemoryLayout<GEMVParams>.stride, index: 3)
            encoder.setBuffer(vector, offset: 0, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            best = Swift.min(best, commands.gpuEndTime - commands.gpuStartTime)
        }
        return Double(rows * columns * 2) / best
    }

    private func report(
        model name: String, directory: URL, context: Int, prefillWidth: Int? = nil
    ) async throws -> String? {
        let url = directory.appendingPathComponent(name)
        try MetalFixtures.requireCheckpoint(url)
        guard let backend = MetalFixtures.backend() else { return nil }
        let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self]).load(at: url)
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: context + 64 + (prefillWidth ?? 0), storage: .none(.float16),
            eviction: .refuse, budgetBytes: 1 << 32)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let prepared = await model.preparingDecode(over: cache)
        guard let decoder = prepared.model.compiledDecoder,
            let decoding = decoder.compiled as? MetalCompiledGraph
        else { return "\(name): no compiled decoder: \(prepared.declined ?? "no reason")" }
        for position in 0 ..< context {
            _ = try decoder.logits(
                token: (position * 37) % weights.architecture.vocabularySize, position: position,
                cache: cache)
        }
        // A prompt chunk instead of a decode step: the region is compiled for the width, then probed the same way.
        var compiled = decoding
        if let prefillWidth {
            let chunked = await prepared.model.preparingPrefill(widths: [prefillWidth], over: cache)
            guard let prefill = chunked.model.compiledPrefills[prefillWidth],
                let region = prefill.compiled as? MetalCompiledGraph
            else { return "\(name): no compiled prefill: \(chunked.declined)" }
            compiled = region
        }

        let roof = try streamingRoof(backend)
        let empty = try compiled.probeEmptySeconds()
        let whole = try compiled.probeDeviceSeconds(omitting: [], cache: cache, iterations: 16)
        let program = compiled.program
        struct Row {
            var launches = 0
            var seconds = 0.0
            var bytes = 0
        }
        var rows: [String: Row] = [:]
        for index in program.steps.indices {
            let step = program.steps[index]
            let label: String
            switch step.kernel {
                case .fixed(let kernel): label = kernel.rawValue
                case .cacheAppend: label = "kv_append"
                case .attentionSplit, .attentionFlash: label = "attention"
            }
            let alone = try compiled.probeStepsSeconds([index], cache: cache, iterations: 6)
            var row = rows[label] ?? Row()
            row.launches += 1
            row.seconds += Swift.max(alone - empty, 0)
            row.bytes += Self.bytes(
                of: step, in: program, attentionLength: context + (prefillWidth ?? 0))
            rows[label] = row
        }
        var lines = [
            "\(name) \(prefillWidth.map { "prefill of \($0)" } ?? "decode") @ \(context) positions, load \(Self.load()): \(program.steps.count) launches, "
                + "whole step \(Self.ms(whole)) ms, empty submission \(Self.ms(empty)) ms, "
                + "streaming read roof \(Self.gbps(roof)) GB/s",
            "  kernel                    launches   alone ms   MB moved    GB/s   of roof"
        ]
        let ordered = rows.sorted { $0.value.seconds > $1.value.seconds }
        var summed = 0.0
        for (label, row) in ordered {
            summed += row.seconds
            let rate = row.seconds > 0 ? Double(row.bytes) / row.seconds : 0
            lines.append(
                "  " + Self.pad(label, 26) + Self.pad("\(row.launches)", 10)
                    + Self.pad(Self.ms(row.seconds), 11)
                    + Self.pad(Self.fixed(Double(row.bytes) / 1e6, 1), 11)
                    + Self.pad(Self.gbps(rate), 8) + Self.fixed(rate / roof * 100, 0) + "%")
        }
        lines.append(
            "  sum of isolated steps \(Self.ms(summed)) ms against the whole step \(Self.ms(whole)) ms "
                + "(isolated steps pay no barrier and overlap nothing, so they need not add up)")
        return lines.joined(separator: "\n")
    }

    private static func load() -> String {
        var loads = [Double](repeating: 0, count: 3)
        unsafe getloadavg(&loads, 3)
        return fixed(loads[0], 2)
    }

    private static func ms(_ seconds: Double) -> String { fixed(seconds * 1e3, 3) }
    private static func gbps(_ rate: Double) -> String { fixed(rate / 1e9, 1) }

    /// `value` to `places` decimals, without a format string.
    private static func fixed(_ value: Double, _ places: Int) -> String {
        var scale = 1.0
        for _ in 0 ..< places { scale *= 10 }
        let ticks = Int((value * scale).rounded())
        guard places > 0 else { return "\(ticks)" }
        var fraction = "\(abs(ticks) % Int(scale))"
        while fraction.count < places { fraction = "0" + fraction }
        return "\(ticks < 0 ? "-" : "")\(abs(ticks) / Int(scale)).\(fraction)"
    }
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    @Test("where a hybrid decode step's device time goes")
    func attribution() async throws {
        var reported = false
        for name in try MetalFixtures.present([
            "Qwen3.5-0.8B-Q8_0.gguf", "Qwen3.5-0.8B-Q4_0.gguf", "Qwen3.5-2B-Q4_K_M.gguf"
        ]) {
            for context in [64, 800] {
                guard
                    let text = try await report(
                        model: name, directory: MetalFixtures.models, context: context)
                else { continue }
                reported = true
                print("[hybrid attribution]\n\(text)")
            }
        }
        if !reported { print("[hybrid attribution] no hybrid checkpoint is here") }
    }

    @Test("where a hybrid prompt chunk's device time goes")
    func prefillAttribution() async throws {
        for name in try MetalFixtures.present(["Qwen3.5-0.8B-Q8_0.gguf", "Qwen3.5-2B-Q4_K_M.gguf"]) {
            guard
                let text = try await report(
                    model: name, directory: MetalFixtures.models, context: 0, prefillWidth: 512)
            else { continue }
            print("[hybrid attribution]\n\(text)")
        }
    }
}
