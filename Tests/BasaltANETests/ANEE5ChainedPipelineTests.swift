import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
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
}
