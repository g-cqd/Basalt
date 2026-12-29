import AemiKernel
import BasaltCore
import Foundation

extension ANEFullTransformer {
    static func compileE5ChainedDecode(
        weights: ModelWeights,
        support: ArchitectureSupport,
        ranges: [Range<Int>],
        pastCapacity: Int
    ) async throws(EngineError) -> ANEE5ChainedPipeline {
        let decodeS = Self.minimumDecodeSequenceWidth
        var built: [MILProgram] = []
        built.reserveCapacity(ranges.count)
        for (i, range) in ranges.enumerated() {
            let spec = ANEFullTransformerProgram.StageSpec(
                layerRange: range,
                sequenceLength: decodeS,
                pastCapacity: pastCapacity,
                includeFinalNorm: i == ranges.count - 1,
                useResidentStateKV: true)
            built.append(
                try ANEFullTransformerProgram.build(
                    weights: weights, support: support, spec: spec))
        }
        let programs = built
        let outcome: Result<ANEE5ChainedPipeline, EngineError> = await withCheckedContinuation {
            cont in
            let thread = Thread {
                do throws(EngineError) {
                    // 0x5 = ANE + CPU (no GPU): keeps compute on ANE while supporting state<> inout
                    // resident KV buffers across macOS builds.
                    let pipeline = try ANEE5ChainedPipeline(
                        programs: programs, deviceMask: .aneAndCPU)
                    cont.resume(returning: .success(pipeline))
                } catch {
                    cont.resume(returning: .failure(error))
                }
            }
            thread.name = "basalt.ane.e5rt.compile"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return try outcome.get()
    }

    func syncPrefilledKVToE5States(_ pipeline: ANEE5ChainedPipeline) throws(EngineError) {
        let snapshot = kvState.withLock { state in (state.kPlanes, state.vPlanes) }
        for layer in 0 ..< architecture.layerCount {
            try pipeline.writeState("kc_\(layer)", data: Self.fp16Data(snapshot.0[layer]))
            try pipeline.writeState("vc_\(layer)", data: Self.fp16Data(snapshot.1[layer]))
        }
    }

    func runE5ChainedDecode(
        pipeline: ANEE5ChainedPipeline,
        token: Int,
        position: Int
    ) throws(EngineError) -> [Float16] {
        let dim = architecture.embeddingDimension
        let nH = architecture.headCount
        let nKV = architecture.keyValueHeadCount
        let hd = architecture.headDimension
        let decodePast = Swift.max(pastCapacity, prefillChunkWidth)
        let decodeS = Self.minimumDecodeSequenceWidth

        let x = try gatherEmbeddingsChannelMajorFP16(tokens: [token], paddedS: decodeS)
        let (qCos, qSin) = buildRoPETables(
            startPos: position, validCount: 1, paddedS: decodeS, heads: nH, headDim: hd)
        let (kCos, kSin) =
            (nKV == nH)
            ? (qCos, qSin)
            : buildRoPETables(
                startPos: position, validCount: 1, paddedS: decodeS, heads: nKV, headDim: hd)

        var mask = [Float16](repeating: Float16(-65_504.0), count: decodeS * decodePast)
        for col in 0 ... position where col < decodePast { mask[col] = 0 }
        // Padding query rows attend to slot 0 so softmax never produces NaN on all--inf rows.
        for qi in 1 ..< decodeS { mask[qi * decodePast] = 0 }

        let kvDim = nKV * hd
        let kvBeg: [Int32] = [0, 0, 0, Int32(position)]
        let kvEnd: [Int32] = [1, Int32(kvDim), 1, Int32(position + 1)]
        let begData = kvBeg.withUnsafeBytes { raw in unsafe Data(raw) }
        let endData = kvEnd.withUnsafeBytes { raw in unsafe Data(raw) }

        try pipeline.writeInput("x", data: Self.fp16Data(x))
        try pipeline.writeInput("qcos", data: qCos)
        try pipeline.writeInput("qsin", data: qSin)
        try pipeline.writeInput("kcos", data: kCos)
        try pipeline.writeInput("ksin", data: kSin)
        try pipeline.writeInput("mask", data: Self.fp16Data(mask))
        try pipeline.writeInput("kv_beg", data: begData)
        try pipeline.writeInput("kv_end", data: endData)

        try pipeline.execute()

        let outBytes = try pipeline.readOutput(byteCount: dim * decodeS * MemoryLayout<Float16>.stride)
        let full: [Float16] = unsafe outBytes.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float16.self))
        }
        // Extract column 0 (the single valid decode token) from the `[1, dim, 1, decodeS]` output.
        var tokenOut = [Float16](repeating: 0, count: dim)
        for c in 0 ..< dim { tokenOut[c] = full[c * decodeS] }
        return tokenOut
    }
}
