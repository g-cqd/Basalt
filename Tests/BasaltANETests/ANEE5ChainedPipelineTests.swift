import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Synchronization
import Testing

@testable import BasaltANE

@Suite("Espresso e5rt chained multi-stage ANE streams")
struct ANEE5ChainedPipelineTests {
    @Test("two-stage ping-pong pipeline with resident state<> buffers runs in one execute() submit")
    func twoStagePingPongWithResidentState() throws {
        guard ANEE5ChainedPipeline.isAvailable else { return }

        // Each stage reads x [1, 16, 1, 16], adds it into resident state kv_s, writes state back,
        // and outputs out = upd + x -> chained via ping-pong hidden[0] <-> hidden[1] onto ONE stream.
        func makeStage(stateName: String) throws -> MILProgram {
            let text = """
                program(1.3)
                [buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]
                {
                  func main<ios18>(tensor<fp16, [1, 16, 1, 16]> x, state<tensor<fp16, [1, 16, 1, 16]>> \(stateName)) {
                    tensor<fp16, [1, 16, 1, 16]> old = read_state(input=\(stateName));
                    tensor<fp16, [1, 16, 1, 16]> upd = add(x=old, y=x);
                    write_state(input=\(stateName), data=upd);
                    tensor<fp16, [1, 16, 1, 16]> out = add(x=upd, y=x);
                  } -> (out);
                }
                """
            return MILProgram(text: text, weights: Data(), inputs: [], outputs: [])
        }

        let pipeline = try ANEE5ChainedPipeline(
            programs: [try makeStage(stateName: "kv_0"), try makeStage(stateName: "kv_1")],
            deviceMask: .aneAndCPU)
        #expect(pipeline.stageCount == 2)
        #expect(pipeline.stateBufferCount == 2)

        try pipeline.zeroStates()
        let ones = [Float16](repeating: 1.0, count: 256)
        let onesData = ones.withUnsafeBytes { raw in unsafe Data(raw) }
        let byteCount = onesData.count

        // Step 1: stage0: kv0=0+1=1, out0=2 -> stage1: kv1=0+2=2, out1=4
        try pipeline.writeInput("x", data: onesData)
        try pipeline.execute()
        let out1 = try decodeFP16(pipeline.readOutput(byteCount: byteCount))
        let kv0_1 = try decodeFP16(pipeline.readState("kv_0", byteCount: byteCount))
        let kv1_1 = try decodeFP16(pipeline.readState("kv_1", byteCount: byteCount))
        #expect(abs(Float(out1[0]) - 4.0) < 1e-2)
        #expect(abs(Float(kv0_1[0]) - 1.0) < 1e-2)
        #expect(abs(Float(kv1_1[0]) - 2.0) < 1e-2)

        // Step 2: stage0: kv0=1+1=2, out0=3 -> stage1: kv1=2+3=5, out1=8 (proves state persisted!)
        try pipeline.writeInput("x", data: onesData)
        try pipeline.execute()
        let out2 = try decodeFP16(pipeline.readOutput(byteCount: byteCount))
        let kv0_2 = try decodeFP16(pipeline.readState("kv_0", byteCount: byteCount))
        let kv1_2 = try decodeFP16(pipeline.readState("kv_1", byteCount: byteCount))
        #expect(abs(Float(out2[0]) - 8.0) < 1e-2)
        #expect(abs(Float(kv0_2[0]) - 2.0) < 1e-2)
        #expect(abs(Float(kv1_2[0]) - 5.0) < 1e-2)

        // zeroStates resets resident state cleanly
        try pipeline.zeroStates()
        try pipeline.writeInput("x", data: onesData)
        try pipeline.execute()
        let outAfterReset = try decodeFP16(pipeline.readOutput(byteCount: byteCount))
        #expect(abs(Float(outAfterReset[0]) - 4.0) < 1e-2)
    }

    @Test("ANEFullTransformer compiles and runs e5rt chained resident-state decode on live checkpoint")
    func fullTransformerE5ChainedDecode() async throws {
        let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
        guard ANEE5ChainedPipeline.isAvailable,
            case .available = ANERuntime.availability,
            FileManager.default.fileExists(atPath: modelPath)
        else { return }

        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: modelPath))
        let support = try ArchitectureSupport(of: weights)
        let spec0 = ANEFullTransformerProgram.StageSpec(
            layerRange: 0 ..< 1, sequenceLength: 1, pastCapacity: 64,
            includeFinalNorm: false, useResidentStateKV: true)
        let spec1 = ANEFullTransformerProgram.StageSpec(
            layerRange: 1 ..< 2, sequenceLength: 1, pastCapacity: 64,
            includeFinalNorm: true, useResidentStateKV: true)
        let p0 = try ANEFullTransformerProgram.build(weights: weights, support: support, spec: spec0)
        let p1 = try ANEFullTransformerProgram.build(weights: weights, support: support, spec: spec1)
        let pipeline = try ANEE5ChainedPipeline(programs: [p0, p1], deviceMask: .aneAndCPU)
        #expect(pipeline.stageCount == 2)
        #expect(pipeline.stateBufferCount == 4)

        let ane = try await ANEFullTransformer.compile(
            weights: weights, prefillChunkWidth: 32, pastCapacity: 64,
            compileDecode: true, useE5ChainedDecode: true)
        #expect(ane.usesE5ChainedDecode)

        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let prompt = [1, 9690, 198, 2683, 359, 253, 5356]
        let prefillState = try ane.prefillNormalisedLastState(tokens: prompt, into: nil)
        let firstLogits = try ane.projectLogits(normalisedState: prefillState, dispatcher: dispatcher)
        let firstToken = firstLogits.indices.max(by: { firstLogits[$0] < firstLogits[$1] }) ?? 0
        #expect(firstLogits.allSatisfy { $0.isFinite })

        // Run 4 decode tokens through the single-submit chained e5rt stream with resident state<> KV
        var next = firstToken
        var pos = prompt.count
        for _ in 0 ..< 4 {
            let state = try ane.decodeNormalisedState(token: next, position: pos)
            let logits = try ane.projectLogits(normalisedState: state, dispatcher: dispatcher)
            #expect(logits.allSatisfy { $0.isFinite })
            next = logits.indices.max(by: { logits[$0] < logits[$1] }) ?? 0
            pos += 1
        }
    }

    private func decodeFP16(_ data: Data) throws -> [Float16] {
        unsafe data.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float16.self))
        }
    }

    @Test("multi-layer e5rt RMSNorm does not overflow FP16 on outlier activations (matches staged)")
    func multiLayerE5MatchesStagedWithoutFP16Overflow() async throws {
        let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-f16.gguf"
        guard ANEE5ChainedPipeline.isAvailable, FileManager.default.fileExists(atPath: modelPath) else { return }
        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: modelPath))
        let support = try ArchitectureSupport(of: weights)
        let arch = weights.architecture
        let dim = arch.embeddingDimension
        let nH = arch.headCount
        let nKV = arch.keyValueHeadCount
        let hd = arch.headDimension
        let kvDim = nKV * hd
        let pastC = 32
        let xArr = (0 ..< dim).map { Float16(sin(Double($0) * 0.13) * 0.5) }
        let qCosArr = [Float16](repeating: 1, count: nH * hd)
        let qSinArr = [Float16](repeating: 0, count: nH * hd)
        let kCosArr = [Float16](repeating: 1, count: kvDim)
        let kSinArr = [Float16](repeating: 0, count: kvDim)
        var e5Mask = [Float16](repeating: Float16(-65504), count: pastC)
        e5Mask[0] = 0
        var stMask = [Float16](repeating: Float16(-65504), count: pastC + 1)
        stMask[pastC] = 0
        func bytes<T>(_ a: [T]) -> Data { a.withUnsafeBytes { raw in unsafe Data(raw) } }
        let zeroKV = bytes([Float16](repeating: 0, count: kvDim * pastC))

        // 8 layers crosses SmolLM2's layer-3 >256 activation outlier, which previously overflowed unscaled FP16 x*x.
        let e5Prog = try ANEFullTransformerProgram.build(
            weights: weights, support: support,
            spec: .init(
                layerRange: 0 ..< 8, sequenceLength: 1, pastCapacity: pastC,
                includeFinalNorm: true, useResidentStateKV: true))
        let stProg = try ANEFullTransformerProgram.build(
            weights: weights, support: support,
            spec: .init(
                layerRange: 0 ..< 8, sequenceLength: 1, pastCapacity: pastC,
                includeFinalNorm: true, useResidentStateKV: false))
        let e5Pipe = try ANEE5ChainedPipeline(programs: [e5Prog], deviceMask: .aneAndCPU)
        let stGraph = try ANECompiledGraph(
            program: stProg, backend: ANEGraphBackend.backendIdentifier, coveredNodes: 0 ..< 1,
            dispatchOverheadSeconds: 0)
        try e5Pipe.zeroStates()
        try e5Pipe.writeInput("x", data: bytes(xArr))
        try e5Pipe.writeInput("qcos", data: bytes(qCosArr))
        try e5Pipe.writeInput("qsin", data: bytes(qSinArr))
        try e5Pipe.writeInput("kcos", data: bytes(kCosArr))
        try e5Pipe.writeInput("ksin", data: bytes(kSinArr))
        try e5Pipe.writeInput("mask", data: bytes(e5Mask))
        try e5Pipe.writeInput("kv_beg", data: bytes([Int32(0), 0, 0, 0]))
        try e5Pipe.writeInput("kv_end", data: bytes([Int32(1), Int32(kvDim), 1, 1]))
        try e5Pipe.execute()
        let e5Out = try decodeFP16(e5Pipe.readOutput(byteCount: dim * 2))

        var stOut = [Float16](repeating: 0, count: dim)
        let err: EngineError? = stGraph.state.withLock { st in
            do throws(EngineError) {
                for (i, b) in st.model.inputs.enumerated() {
                    switch b.name {
                        case "x": try st.model.write(bytes(xArr), toInput: i)
                        case "qcos": try st.model.write(bytes(qCosArr), toInput: i)
                        case "qsin": try st.model.write(bytes(qSinArr), toInput: i)
                        case "kcos": try st.model.write(bytes(kCosArr), toInput: i)
                        case "ksin": try st.model.write(bytes(kSinArr), toInput: i)
                        case "mask": try st.model.write(bytes(stMask), toInput: i)
                        default: try st.model.write(zeroKV, toInput: i)
                    }
                }
                try st.model.evaluate()
                var h = MutableTensor(dataType: .float16, shape: try TensorShape([dim]))
                for (i, b) in st.model.outputs.enumerated() where b.name == "out" {
                    try st.model.read(output: i, into: &h)
                    stOut = ANEFullTransformer.extractFloat16Array(h)
                }
                return nil
            } catch { return error }
        }
        if let err { throw err }
        let maxAbs = e5Out.map { abs(Float($0)) }.max() ?? 0
        let diff = zip(e5Out, stOut).map { abs(Float($0) - Float($1)) }.max() ?? .infinity
        #expect(maxAbs > 1.0)
        #expect(diff < 0.25)
    }
}
