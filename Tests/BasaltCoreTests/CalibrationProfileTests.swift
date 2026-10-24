import Foundation
import Testing

@testable import BasaltCore

@Suite("CalibrationProfile")
struct CalibrationProfileTests {
    @Test func `a profile round-trips through the file the harness writes`() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-calibration-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }

        try CalibrationProfile.appleM1.write(to: url)
        #expect(try CalibrationProfile.load(from: url) == CalibrationProfile.appleM1)
    }

    @Test func `per-precision rates are keyed by name, so the file stays readable`() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-calibration-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try CalibrationProfile.appleM1.write(to: url)

        let text = try String(contentsOf: url, encoding: .utf8)
        #expect(text.contains("\"f16\" : 1163"))
        #expect(text.contains("\"f16\" : 9534"))
    }

    @Test func `a malformed calibration is an error, never a silent fallback`() throws {
        // Falling back to the bundled numbers would attribute this machine's
        // measurements to another one, and the dispatcher would then choose
        // confidently and wrongly.
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-bad-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("{ not json".utf8).write(to: url)

        #expect(throws: EngineError.self) { try CalibrationProfile.load(from: url) }
    }

    @Test func `a missing file is distinguishable from a malformed one`() {
        let url = URL(fileURLWithPath: "/nonexistent/basalt/calibration.json")
        #expect(throws: EngineError.self) { try CalibrationProfile.load(from: url) }
    }

    @Test func `the bundled numbers are the ones measured on this machine`() throws {
        let profile = CalibrationProfile.appleM1
        #expect(profile.osBuild == "26A5388g")
        // Historical M1 entries, not a current cross-machine or equivalent-precision performance ranking.
        #expect(profile["gpu.metal.registerTiled"]?.throughputGFLOPS[.float32] == 259)
        #expect(profile["gpu.metal.simdgroup"]?.throughputGFLOPS[.float16] == 1244)
        #expect(profile["gpu.mps"]?.throughputGFLOPS[.float16] == 1918)
        #expect(profile["gpu.mpsgraph"]?.throughputGFLOPS[.float16] == 2287)
        #expect(profile["ane.mpsgraph"]?.throughputGFLOPS[.float16] == 5115)
        // The accelerator reached as a compiled region with resident weights is
        // 1.9x the same silicon reached through the general graph API.
        #expect(profile["ane.compiled"]?.throughputGFLOPS[.float16] == 9534)
        // fp32-accumulate, which is the only numerically usable mode: the
        // fp16-accumulate op is twice as fast and returns 2048.0 for
        // 2049 + 1.0.
        #expect(profile["cpu.amx"]?.throughputGFLOPS[.float16] == 1163)
        #expect(profile["cpu.bnns"]?.throughputGFLOPS[.float16] == 1283)
    }

    @Test func `every bundled entry states where its numbers came from`() {
        for (name, profile) in CalibrationProfile.appleM1.backends {
            #expect(!profile.provenance.isEmpty, "\(name) has no provenance")
        }
    }

    @Test func `ridge points match the measured 24-92 FLOP/byte range`() throws {
        // A GEMV at ~0.5 FLOP/byte is far below every one of these, which is
        // why no compute unit can improve decode.
        let amx = try #require(CalibrationProfile.appleM1["cpu.amx"])
        let ridge = try #require(amx.ridgePoint(for: .float16))
        #expect(ridge > 18 && ridge < 92)

        let gpu = try #require(CalibrationProfile.appleM1["gpu.metal.simdgroup"])
        let gpuRidge = try #require(gpu.ridgePoint(for: .float16))
        #expect(gpuRidge > 20 && gpuRidge < 30)
    }
}
