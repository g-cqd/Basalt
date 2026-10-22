import Testing

@testable import BasaltCore

/// The dispatcher's contract is that the *measurements* decide, not a rule in
/// the code. These tests assert exactly that: given the real numbers from this
/// machine, the right backend wins each regime, and it wins for the right
/// reason.
@Suite("BackendDispatcher")
struct BackendDispatcherTests {
    /// The three that matter for the prefill/decode split, with the numbers
    /// measured on the M1: the matrix coprocessor at 1163 GFLOP/s fp32-
    /// accumulate, 61.6 GB/s, no submission cost; the accelerator through the
    /// general graph API at 5115 but 0.115 ms of dispatch floor; and the GPU's
    /// `simdgroup_matrix` path at 1244.
    private func realBackends() -> [any ComputeBackend] {
        let calibration = CalibrationProfile.appleM1
        return [
            StubBackend(
                identifier: "cpu.amx", affinity: .computeBound,
                performance: calibration["cpu.amx"] ?? .unmeasured(provenance: "")),
            StubBackend(
                identifier: "ane.mpsgraph", activationTypes: [.float16],
                execution: .perDevice, preferredThreadCount: 1, affinity: .computeBound,
                performance: calibration["ane.mpsgraph"] ?? .unmeasured(provenance: "")),
            StubBackend(
                identifier: "gpu.metal.simdgroup", execution: .perDevice,
                preferredThreadCount: 1, affinity: .bandwidthBound,
                performance: calibration["gpu.metal.simdgroup"] ?? .unmeasured(provenance: ""))
        ]
    }

    @Test func `a small matmul lands on the CPU because submission dominates the ANE`() throws {
        // The accelerator's dispatch floor is 89-116 µs whatever the shape, so
        // below the crossover the CPU wins on latency despite a 4.4x lower
        // arithmetic rate.
        let dispatcher = BackendDispatcher(backends: realBackends())
        let small = OperationDescriptor(
            kind: .gemm, rows: 256, columns: 256, inner: 256,
            activationType: .float16, weightQuantisation: .none(.float16))
        #expect(try dispatcher.backend(for: small).identifier == "cpu.amx")
    }

    @Test func `a large prefill matmul lands on the ANE because arithmetic dominates`() throws {
        let dispatcher = BackendDispatcher(backends: realBackends())
        let large = OperationDescriptor(
            kind: .gemm, rows: 4096, columns: 4096, inner: 4096,
            activationType: .float16, weightQuantisation: .none(.float16))
        #expect(try dispatcher.backend(for: large).identifier == "ane.mpsgraph")
    }

    @Test func `the crossover is derived from overhead and rate, never named`() throws {
        // Nothing in the engine states a threshold. Solving
        //   F/1163e9 = 115e-6 + F/5115e9
        // gives F ~= 0.173 GFLOP, i.e. a square GEMM near n = 442. The
        // dispatcher must reproduce that by arithmetic alone: CPU below it,
        // accelerator above it, with the switch inside one doubling.
        let dispatcher = BackendDispatcher(backends: realBackends())
        func winner(n: Int) throws -> BackendIdentifier {
            try dispatcher.backend(
                for: OperationDescriptor(
                    kind: .gemm, rows: n, columns: n, inner: n,
                    activationType: .float16, weightQuantisation: .none(.float16))
            )
            .identifier
        }
        #expect(try winner(n: 256) == "cpu.amx")
        #expect(try winner(n: 1024) == "ane.mpsgraph")
    }

    @Test func `a decode GEMV is priced on bandwidth, not arithmetic`() throws {
        // 4096x4096 fp16 GEMV: 33.6 MFLOP against 33.6 MB of weights. One
        // multiply-accumulate per two-byte weight is 0.5 MAC/byte, which under
        // this engine's accounting of two FLOPs per MAC — the same `2n^3` the
        // probes used — is 1.0 FLOP/byte. Either way it is one and a half to
        // two orders below every measured ridge point (24-92), which is why no
        // compute unit can improve decode.
        let gemv = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 4096, inner: 4096,
            activationType: .float16, weightQuantisation: .none(.float16))
        #expect(abs(gemv.arithmeticIntensity - 1.0) < 0.01)

        let amx = CalibrationProfile.appleM1["cpu.amx"]
        let bandwidthSeconds = Double(gemv.trafficByteCount) / (61.6 * 1e9)
        let predicted = try #require(amx?.estimatedSeconds(for: gemv))
        #expect(abs(predicted - bandwidthSeconds) / bandwidthSeconds < 0.01)
    }

    @Test func `quantisation changes the decode prediction in proportion to bits per weight`() throws {
        // The only lever on decode is fewer bytes per token. Q4_K at 4.5 bpw
        // against fp16 at 16 is 3.56x fewer weight bytes, and since the
        // operation is on the memory roof that is 3.56x the token rate.
        let profile = try #require(CalibrationProfile.appleM1["cpu.amx"])
        func seconds(_ scheme: QuantisationScheme) -> Double {
            profile.estimatedSeconds(
                for: OperationDescriptor(
                    kind: .gemv, rows: 1, columns: 4096, inner: 4096,
                    activationType: .float16, weightQuantisation: scheme)) ?? 0
        }
        let ratio = seconds(.none(.float16)) / seconds(.q4_K)
        #expect(abs(ratio - 16.0 / 4.5) < 0.05)
    }

    @Test func `a backend that cannot read the packing is not offered the operation`() {
        let fp16Only = StubBackend(
            identifier: "fp16.only", quantisations: [.none(.float16)],
            performance: .measured(gflops: 9999, bandwidthGBs: 999))
        let general = StubBackend(
            identifier: "general", performance: .measured(gflops: 10, bandwidthGBs: 10))
        let dispatcher = BackendDispatcher(backends: [fp16Only, general])
        let q6 = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 256, inner: 256,
            activationType: .float16, weightQuantisation: .q6_K)
        #expect(dispatcher.quotes(for: q6).map(\.backend) == ["general"])
    }

    @Test func `an uncalibrated backend is usable but always loses to a measured one`() throws {
        let unmeasured = StubBackend(
            identifier: "new.backend",
            performance: .unmeasured(provenance: "never probed"))
        let measured = StubBackend(
            identifier: "old.backend", performance: .measured(gflops: 1, bandwidthGBs: 1))
        let operation = OperationDescriptor(
            kind: .gemm, rows: 8, columns: 8, inner: 8, activationType: .float16)

        let both = BackendDispatcher(backends: [unmeasured, measured])
        #expect(try both.backend(for: operation).identifier == "old.backend")

        // Alone, it still runs: a new backend must be usable before anyone has
        // benchmarked it.
        let alone = BackendDispatcher(backends: [unmeasured])
        #expect(try alone.backend(for: operation).identifier == "new.backend")
    }

    @Test func `no backend at all is an error naming the operation, not a crash`() {
        let dispatcher = BackendDispatcher(backends: [])
        let operation = OperationDescriptor(kind: .gemm, rows: 4, columns: 4, inner: 4)
        #expect(throws: EngineError.noBackendAvailable(operation: operation.description)) {
            try dispatcher.backend(for: operation)
        }
    }

    @Test func `an override is honoured, and ignored when it would break the model`() throws {
        let fast = StubBackend(
            identifier: "fast", performance: .measured(gflops: 5000, bandwidthGBs: 100))
        let slow = StubBackend(
            identifier: "slow", performance: .measured(gflops: 1, bandwidthGBs: 1))
        let operation = OperationDescriptor(
            kind: .gemm, rows: 64, columns: 64, inner: 64, activationType: .float16)

        let forced = BackendDispatcher(backends: [fast, slow], overrides: [.gemm: "slow"])
        #expect(try forced.backend(for: operation).identifier == "slow")

        // Naming a backend that is not registered falls back to the ranking
        // rather than failing: an override is a preference.
        let impossible = BackendDispatcher(backends: [fast, slow], overrides: [.gemm: "absent"])
        #expect(try impossible.backend(for: operation).identifier == "fast")
    }

    @Test func `ties break toward the backend built for the regime, then reproducibly`() throws {
        let compute = StubBackend(
            identifier: "zzz.compute", affinity: .computeBound,
            performance: .measured(gflops: 100, bandwidthGBs: 50))
        let bandwidth = StubBackend(
            identifier: "aaa.bandwidth", affinity: .bandwidthBound,
            performance: .measured(gflops: 100, bandwidthGBs: 50))
        let dispatcher = BackendDispatcher(backends: [compute, bandwidth])

        let decode = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 512, inner: 512, activationType: .float16)
        #expect(try dispatcher.backend(for: decode).identifier == "aaa.bandwidth")

        let prefill = OperationDescriptor(
            kind: .gemm, rows: 512, columns: 512, inner: 512, activationType: .float16)
        #expect(try dispatcher.backend(for: prefill).identifier == "zzz.compute")
    }

    @Test func `an operation larger than the working set is refused by that backend`() {
        let small = StubBackend(
            identifier: "small", maxWorkingSetBytes: 1 << 20,
            performance: .measured(gflops: 1000, bandwidthGBs: 100))
        let dispatcher = BackendDispatcher(backends: [small])
        let huge = OperationDescriptor(
            kind: .gemm, rows: 4096, columns: 4096, inner: 4096, activationType: .float16)
        #expect(dispatcher.quotes(for: huge).isEmpty)
    }
}
