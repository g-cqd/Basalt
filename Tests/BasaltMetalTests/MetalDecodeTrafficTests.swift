import BasaltBackends
import BasaltFormats
import CBasaltMeter
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// How many *bytes* a decode step moves, and which dispatches move them.
///
/// **The lead this suite was built to confirm or destroy — and it destroyed
/// it.** A whole-SoC DRAM read counter over one generation window had put
/// `mlx-qwen` at 444.7 MB per token against 278.1 MB of weights — 1.60x — where
/// `qwen2.5-0.5b-instruct-q8_0` came back at 1.04x: supposedly 160 MB per token
/// the GGUF path does not move, 2.6 ms at the roof, against a hole of 1.68 ms.
/// Measured properly, the region reads **341.1 MB — 1.23x its weights — and the
/// GGUF path reads 608.0 MB against 525.1 resident, 1.16x.** A seven-point
/// difference, not fifty-six; the excess-traffic hypothesis is dead. The 444.7
/// was one reading, on one instrument, over a window holding a whole process,
/// and the calibration below shows that instrument over-reads by 1.39x at two
/// passes. This project has lost a pass each to three different measurement
/// artefacts, and a single window is the one it keeps losing them to.
///
/// The same run re-attributed the region: the GEMVs are 92.6% of its bytes at
/// 58.2 GB/s — at the roof — and attention is 5.3% of the bytes, 18% of the
/// time, at 13.1 GB/s. That number is what made the reduction's accumulator
/// worth moving into registers; see `attention_split2_*`.
///
/// **So the reading is taken differently here, and the difference is the whole
/// method.** Not one window over a generation, but the same region encoded
/// 1, 2, 4 and 8 times per submission with the submission count divided to
/// match, so that *four differently shaped windows hold the same amount of
/// region*. Everything that is not the region — the host's encode, the command
/// buffer, IOReport's own sampler, whatever else the machine is doing — is
/// per-submission or per-second and therefore differs between those four; the
/// region's own traffic is the part that does not. Four totals that agree is a
/// measurement. Four that do not are a bound, and the suite says which it got.
///
/// **The counter is calibrated before it is believed.** ``calibration()`` reads
/// a buffer of a size this machine's 8 MB system level cache cannot hold, a
/// known number of times, and asks the counter how many bytes that was. A
/// counter that comes back at the arithmetic is one whose *absolute* readings
/// can be quoted; one that comes back at half of it can still be differenced but
/// cannot be compared against a checkpoint's size — which is what convicted the
/// 1.60x above.
///
/// **Attribution is dispatch removal, priced in bytes rather than seconds.**
/// ``MetalCompiledGraph/probeRepeatedSeconds(omitting:cache:repeats:iterations:)``
/// is ``MetalCompiledGraph/probeDeviceSeconds(omitting:cache:iterations:regrouping:barriers:)``'s
/// instrument — the kernel unchanged, the pipeline unchanged, one category's
/// launches simply not encoded — wrapped in a meter instead of a clock. The
/// difference a category makes to the byte total is the bytes that category's
/// dispatches move, and no static model of the bindings can say that: a step
/// bound to a 68 MB buffer may read one row of it or all of it, and which one it
/// does is the question.
///
/// Reported, never asserted. Skipped when the checkpoint is absent.
@Suite("Decode DRAM traffic census", .serialized, .measurementOnly)
struct MetalDecodeTrafficTests {
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    // MARK: The meter

    /// DRAM bytes and wall seconds over `body`.
    ///
    /// - Returns: `nil` when the counters could not be opened, which a caller
    ///   reports rather than reads as zero traffic.
    /// - Complexity: two IOReport samples plus `body`.
    private static func metering<Result>(
        _ body: () throws -> Result
    ) rethrows -> (result: Result, read: Double, write: Double, seconds: Double)? {
        guard let meter = unsafe basalt_meter_start() else {
            _ = try body()
            return nil
        }
        let result = try body()
        let sample = unsafe basalt_meter_stop(meter)
        guard sample.available != 0 else { return nil }
        return (result, sample.dram_read_bytes, sample.dram_write_bytes, sample.seconds)
    }

    // MARK: Calibration

    /// A grid-strided read of a whole buffer, and nothing else. The least
    /// constrained read this GPU can be asked for, so the bytes it moves are the
    /// bytes it was pointed at and the counter has nothing to hide behind.
    private static let calibrationSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void traffic_sweep(device const uint4 *w [[buffer(0)]],
                                  device float *y [[buffer(1)]],
                                  constant uint &count [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint total [[threads_per_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
            uint4 acc = 0;
            for (uint u = gid; u < count; u += total) { acc += w[u]; }
            const float t = simd_sum(float(acc.x ^ acc.y ^ acc.z ^ acc.w));
            if (lane == 0 && t == 12345.678f) { y[gid / 32] = t; }
        }
        """

    @Test("the DRAM read counter against a known number of bytes")
    func calibration() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let device = backend.context.device
        let queue = backend.context.queue

        // 256 MB: thirty-two times the system level cache, so a second pass over
        // it cannot be served from anywhere but DRAM. The three readings this
        // project once had above the hardware roof were all arms meeting the
        // previous arm's bytes in that cache.
        let bytes = 256 * 1_048_576
        guard let weights = device.makeBuffer(length: bytes, options: .storageModePrivate),
            let sink = device.makeBuffer(length: 1 << 20, options: .storageModePrivate),
            // A buffer rather than `setBytes`, which takes an `UnsafeRawPointer`
            // and would put the one `unsafe` in this file at the least
            // interesting place in it.
            let count = device.makeBuffer(length: 4, options: .storageModeShared),
            let library = try? device.makeLibrary(source: Self.calibrationSource, options: nil),
            let function = library.makeFunction(name: "traffic_sweep"),
            let pipeline = try? device.makeComputePipelineState(function: function)
        else {
            print("[traffic calibration] the device refused the fixture")
            return
        }
        // The one raw-pointer write in this suite, and it is four bytes into a
        // buffer this function allocated two lines above.
        unsafe count.contents().storeBytes(of: UInt32(bytes / 16), as: UInt32.self)

        /// `passes` dispatches over the whole buffer, in one submission.
        func sweep(_ passes: Int) {
            guard let commands = queue.makeCommandBufferWithUnretainedReferences(),
                let encoder = commands.makeComputeCommandEncoder()
            else { return }
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(weights, offset: 0, index: 0)
            encoder.setBuffer(sink, offset: 0, index: 1)
            encoder.setBuffer(count, offset: 0, index: 2)
            for _ in 0 ..< passes {
                encoder.dispatchThreadgroups(
                    MTLSize(width: 4096, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
        }

        sweep(2)  // Warm the pipeline and fault the allocation in.
        var lines = ["[traffic calibration] 256 MB buffer, grid-strided uint4 read"]
        var ratios: [Double] = []
        for passes in [2, 4, 8, 16] {
            guard let measured = Self.metering({ sweep(passes) }) else {
                print("[traffic calibration] the counters are unavailable")
                return
            }
            let expected = Double(passes) * Double(bytes)
            let ratio = measured.read / expected
            ratios.append(ratio)
            lines.append(
                "  " + Self.pad("\(passes) passes", 12)
                    + Self.pad("expect " + Self.megabytes(expected) + " MB", 20)
                    + Self.pad("read " + Self.megabytes(measured.read) + " MB", 18)
                    + "ratio " + Self.rounded(ratio, places: 3)
                    + "  at " + Self.rounded(measured.read / measured.seconds / 1e9, places: 1)
                    + " GB/s")
        }
        // The slope over the sweep, which drops whatever constant the window
        // carries — the same arithmetic the region census below rests on.
        if let first = ratios.first, let last = ratios.last {
            lines.append(
                "  ratio at the smallest window \(Self.rounded(first, places: 3)), "
                    + "at the largest \(Self.rounded(last, places: 3))")
        }
        print(lines.joined(separator: "\n"))
    }

    // MARK: The region census

    /// One arm of the census: what it leaves out, and what that cost in bytes.
    private struct Arm {
        let label: String
        let omitted: Set<MetalGraphStep.Category>
        let launches: Int
        var read = 0.0
        var write = 0.0
        var seconds = Double.infinity
        var regions = 0
    }

    /// The traffic census for one checkpoint, or `nil` when it is not here.
    ///
    /// - Complexity: one compile, `context` real decode steps, and
    ///   `passes · (categories + 5)` metered submissions.
    private func census(model name: String, context: Int) async throws -> String? {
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
        guard let decoder = prepared.model.compiledDecoder,
            let compiled = decoder.compiled as? MetalCompiledGraph
        else { return "\(name): no compiled Metal decoder" }

        // Real steps first, so the ring is a plausible length and every buffer
        // holds realistic magnitudes rather than a fresh allocation's zeroes.
        for position in 0 ..< context {
            _ = try decoder.logits(
                token: position % architecture.vocabularySize, position: position, cache: cache)
        }

        var lines = [
            "\(name) @ \(context) positions: \(compiled.stepCount) launches in "
                + "\(compiled.barrierCount + 1) groups, "
                + "\(Self.megabytes(Double(compiled.program.residentByteCount))) MB resident "
                + "weights, "
                + "\(Self.megabytes(Double(compiled.program.activationByteCount))) MB activations"
        ]

        // MARK: Is the region's traffic linear in how many of it a window holds?

        // Thirty-two regions every time, spread over four different submission
        // shapes. A byte total that is the same in all four is the region's own;
        // one that rises as the submissions multiply is the submission's.
        let held = 32
        lines.append("  same 32 regions, four submission shapes:")
        var totals: [Double] = []
        for repeats in [1, 2, 4, 8] {
            let iterations = held / repeats
            guard
                let measured = try Self.metering({
                    try compiled.probeRepeatedSeconds(
                        omitting: [], cache: cache, repeats: repeats, iterations: iterations)
                })
            else {
                lines.append("  the counters are unavailable")
                return lines.joined(separator: "\n")
            }
            totals.append(measured.read)
            let device = measured.result.min() ?? 0
            lines.append(
                "    " + Self.pad("\(iterations) x \(repeats)", 10)
                    + Self.pad(Self.megabytes(measured.read) + " MB read", 18)
                    + Self.pad(Self.megabytes(measured.read / Double(held)) + " MB / region", 22)
                    + Self.pad(Self.megabytes(measured.write) + " MB written", 20)
                    + "min device " + Self.milliseconds(device / Double(repeats)) + " ms")
        }
        if let low = totals.min(), let high = totals.max(), low > 0 {
            lines.append(
                "    spread over the four shapes: "
                    + Self.rounded((high - low) / low * 100, places: 1) + "%")
        }
        // The floor: submissions of the same shape holding no dispatches at all.
        if let empty = Self.metering({
            try? compiled.probeRepeatedSeconds(
                omitting: Set(MetalGraphStep.Category.allCases), cache: cache,
                repeats: 8, iterations: 4)
        }) {
            lines.append(
                "    every category dropped: " + Self.megabytes(empty.read) + " MB over "
                    + "32 empty regions")
        }

        // MARK: Which dispatches move them

        var arms = [Arm(label: "whole region", omitted: [], launches: compiled.stepCount)]
        for category in MetalGraphStep.Category.allCases {
            let count = compiled.program.steps.count { $0.category == category }
            guard count > 0 else { continue }
            arms.append(Arm(label: "drop " + category.rawValue, omitted: [category], launches: count))
        }

        // Interleaved pass by pass, because the contamination this instrument
        // has is drift: another process waking up between the control and an arm
        // would be read as that category's bytes. Eight passes of eight regions
        // rather than one of sixty-four, alternated, so a drift lands on every
        // arm equally.
        let passes = 8
        let repeats = 8
        for _ in 0 ..< passes {
            for index in arms.indices {
                guard
                    let measured = try Self.metering({
                        try compiled.probeRepeatedSeconds(
                            omitting: arms[index].omitted, cache: cache, repeats: repeats,
                            iterations: 1)
                    })
                else { continue }
                arms[index].read += measured.read
                arms[index].write += measured.write
                arms[index].regions += repeats
                arms[index].seconds = Swift.min(
                    arms[index].seconds, (measured.result.min() ?? 0) / Double(repeats))
            }
        }

        guard arms[0].regions > 0 else {
            lines.append("  the counters are unavailable")
            return lines.joined(separator: "\n")
        }
        let whole = arms[0].read / Double(arms[0].regions)
        let wholeSeconds = arms[0].seconds
        lines.append(
            "  whole region: " + Self.megabytes(whole) + " MB read, "
                + Self.megabytes(arms[0].write / Double(arms[0].regions)) + " MB written, "
                + Self.milliseconds(wholeSeconds) + " ms device, "
                + Self.rounded(whole / wholeSeconds / 1e9, places: 1) + " GB/s")
        var accounted = 0.0
        for arm in arms.dropFirst() where arm.regions > 0 {
            let without = arm.read / Double(arm.regions)
            let share = whole - without
            accounted += share
            let rate =
                arm.seconds < wholeSeconds && wholeSeconds - arm.seconds > 0
                ? Self.rounded(share / (wholeSeconds - arm.seconds) / 1e9, places: 1) + " GB/s"
                : "-"
            lines.append(
                "    " + Self.pad(arm.label, 20) + Self.pad("\(arm.launches)", 6) + "launches  "
                    + Self.pad(Self.megabytes(share) + " MB", 14)
                    + Self.pad(
                        Self.rounded(whole > 0 ? share / whole * 100 : 0, places: 1) + "%", 9)
                    + Self.pad(Self.milliseconds(wholeSeconds - arm.seconds) + " ms", 11)
                    + rate)
        }
        lines.append(
            "    " + Self.pad("unattributed", 20) + Self.pad("-", 6) + "launches  "
                + Self.pad(Self.megabytes(whole - accounted) + " MB", 14)
                + Self.rounded(whole > 0 ? (whole - accounted) / whole * 100 : 0, places: 1) + "%")
        return lines.joined(separator: "\n")
    }

    @Test("how many bytes a decode step moves, and which dispatches move them")
    func traffic() async throws {
        var reported = false
        // `mlx-qwen` and `qwen2.5-0.5b-instruct-q8_0` are the same architecture
        // at different bit widths, and the pair is the whole question: their
        // measured traffic per token divided by their weights differs by a
        // factor the projections cannot account for, because the projections are
        // at the read roof on both.
        for name in try MetalFixtures.present(["mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf"]) {
            guard let report = try await census(model: name, context: 800) else { continue }
            reported = true
            print("[traffic census]\n\(report)")
        }
        if !reported { print("[traffic census] neither checkpoint is here") }
    }

    // MARK: Formatting

    /// - Complexity: O(*width*).
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    /// - Complexity: O(1).
    private static func megabytes(_ bytes: Double) -> String { rounded(bytes / 1e6, places: 1) }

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
}
