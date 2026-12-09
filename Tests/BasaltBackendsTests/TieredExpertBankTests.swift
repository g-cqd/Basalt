import BasaltBackends
import BasaltCore
import Foundation
import Testing

/// Direct-I/O (`F_NOCACHE`) `TieredExpertBank` streaming parity, LRU eviction, memory-pressure trimming, and bounds
/// validation against in-memory `QwenMoEFeedForward`.
@Suite("Tiered MoE SSD/RAM expert streaming")
struct TieredExpertBankTests {
    @Test func `streamed F_NOCACHE expert bank matches in-memory MoE forward bit for bit under LRU eviction`()
        throws
    {
        let hidden = 16
        let inter = 8
        let experts = 6
        let topK = 2
        let tokens = 3
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-expert-bank-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        func f32Data(_ values: [Float]) -> Data {
            values.withUnsafeBytes { raw in unsafe Data(raw) }
        }
        var blob = Data()
        var memExperts: [QwenMoEFeedForward.ExpertWeights] = []
        var locations: [TieredExpertBank.ExpertKey: TieredExpertBank.ExpertLocation] = [:]

        for e in 0 ..< experts {
            let gVals = (0 ..< hidden * inter).map { Float(sin(Double($0 + e * 37) * 0.21)) * 0.4 }
            let uVals = (0 ..< hidden * inter).map { Float(cos(Double($0 + e * 53) * 0.19)) * 0.4 }
            let dVals = (0 ..< inter * hidden).map { Float(sin(Double($0 + e * 71) * 0.17)) * 0.4 }
            let gOff = blob.count
            let gData = f32Data(gVals)
            blob.append(gData)
            let uOff = blob.count
            let uData = f32Data(uVals)
            blob.append(uData)
            let dOff = blob.count
            let dData = f32Data(dVals)
            blob.append(dData)

            let gDesc = try TensorDescriptor(
                name: "e\(e).gate", shape: TensorShape([hidden, inter]), quantisation: .none(.float32),
                dataOffset: gOff)
            let uDesc = try TensorDescriptor(
                name: "e\(e).up", shape: TensorShape([hidden, inter]), quantisation: .none(.float32),
                dataOffset: uOff)
            let dDesc = try TensorDescriptor(
                name: "e\(e).down", shape: TensorShape([inter, hidden]), quantisation: .none(.float32),
                dataOffset: dOff)
            memExperts.append(
                .init(
                    gate: try TensorView(descriptor: gDesc, bytes: gData),
                    up: try TensorView(descriptor: uDesc, bytes: uData),
                    down: try TensorView(descriptor: dDesc, bytes: dData)))
            locations[.init(layer: 0, expert: e)] = .init(gate: gDesc, up: uDesc, down: dDesc)
        }
        try blob.write(to: tempURL)

        let routerVals = (0 ..< hidden * experts).map { Float(cos(Double($0 * 13 + 5) * 0.23)) * 0.5 }
        let routerView = try TensorView(
            descriptor: TensorDescriptor(
                name: "router", shape: TensorShape([hidden, experts]), quantisation: .none(.float32), dataOffset: 0),
            bytes: f32Data(routerVals))
        let xVals = (0 ..< hidden * tokens).map { Float(sin(Double($0 * 7 + 1) * 0.31)) }
        let xView = try TensorView(
            descriptor: TensorDescriptor(
                name: "x", shape: TensorShape([hidden, tokens]), quantisation: .none(.float32), dataOffset: 0),
            bytes: f32Data(xVals))
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])

        // 1. In-memory reference
        let refWeights = QwenMoEFeedForward.LayerWeights(router: routerView, experts: memExperts)
        let refOut =
            try QwenMoEFeedForward.forward(
                input: xView, weights: refWeights, topK: topK, dispatcher: dispatcher
            )
            .toFloat32Array()

        // 2. Tiered F_NOCACHE bank sized to hold only 2 experts at a time (forces streaming + LRU eviction).
        let oneExpertBytes = try #require(locations[.init(layer: 0, expert: 0)]).totalBytes
        let bank = try TieredExpertBank(url: tempURL, locations: locations, budgetBytes: oneExpertBytes * 2)
        let tiered = QwenMoEFeedForward.TieredLayerWeights(
            layerIndex: 0, router: routerView, expertCount: experts, expertBank: bank)
        let streamedOut =
            try QwenMoEFeedForward.forward(
                input: xView, weights: tiered, topK: topK, dispatcher: dispatcher
            )
            .toFloat32Array()

        // 0-ULP bit-for-bit identical!
        #expect(streamedOut == refOut)
        let st1 = bank.stats()
        #expect(st1.misses >= 2 && st1.residentExperts <= 2 && st1.bytesStreamedFromDisk >= oneExpertBytes * 2)

        // Prefetch two experts and verify hits + trim(0) eviction
        bank.prefetch(layer: 0, experts: [0, 1])
        let beforeHit = bank.stats().hits
        _ = try bank.expert(layer: 0, index: 0)
        #expect(bank.stats().hits == beforeHit + 1)
        let evicted = bank.trim(toBudgetBytes: 0)
        #expect(evicted == 2 && bank.stats().residentBytes == 0)
    }

    @Test func `rejects out-of-bounds expert offsets cleanly`() throws {
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-expert-oob-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempURL) }
        try Data(count: 64).write(to: tempURL)
        let badDesc = try TensorDescriptor(
            name: "oob", shape: TensorShape([16, 16]), quantisation: .none(.float32), dataOffset: 32)
        let bank = try TieredExpertBank(
            url: tempURL,
            locations: [.init(layer: 0, expert: 0): .init(gate: badDesc, up: badDesc, down: badDesc)],
            budgetBytes: 4096)
        #expect(throws: EngineError.self) {
            _ = try bank.expert(layer: 0, index: 0)
        }
    }

    @Test func `TieredExpertBank.build slices 3D stacked GGUF MoE weights and matches in-memory forward`() throws {
        let hidden = 16
        let inter = 8
        let experts = 4
        let topK = 2
        let tokens = 2
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-moe-3d-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        func f32(_ count: Int, seed: Int) -> Data {
            (0 ..< count).map { Float(sin(Double($0 * 13 + seed) * 0.19)) * 0.35 }
                .withUnsafeBytes { raw in unsafe Data(raw) }
        }
        var blob = Data()
        func append(_ d: Data) -> Int {
            let off = blob.count
            blob.append(d)
            return off
        }
        let rOff = append(f32(hidden * experts, seed: 1))
        let gOff = append(f32(hidden * inter * experts, seed: 2))
        let uOff = append(f32(hidden * inter * experts, seed: 3))
        let dOff = append(f32(inter * hidden * experts, seed: 4))
        try blob.write(to: tempURL)

        let file = try MappedFile(contentsOf: tempURL)
        let arch = ArchitectureMetadata(
            architecture: "qwen35moe", layerCount: 1, embeddingDimension: hidden,
            feedForwardDimension: inter, headCount: 2, keyValueHeadCount: 2, headDimension: 8,
            vocabularySize: 32, contextLength: 64, normEpsilon: 1e-6, ropeTheta: 10_000,
            ropePairing: .splitHalves, activation: .silu, tiesWordEmbeddings: false,
            sparsity: SparseActivation(
                expertCount: experts, activeExpertCount: topK, expertFeedForwardDimension: inter))
        let placements = [
            TensorPlacement(
                descriptor: try TensorDescriptor(
                    name: "blk.0.ffn_gate_inp.weight", shape: TensorShape([hidden, experts]),
                    quantisation: .none(.float32), dataOffset: rOff), file: file, baseOffset: 0),
            TensorPlacement(
                descriptor: try TensorDescriptor(
                    name: "blk.0.ffn_gate_exps.weight", shape: TensorShape([hidden, inter, experts]),
                    quantisation: .none(.float32), dataOffset: gOff), file: file, baseOffset: 0),
            TensorPlacement(
                descriptor: try TensorDescriptor(
                    name: "blk.0.ffn_up_exps.weight", shape: TensorShape([hidden, inter, experts]),
                    quantisation: .none(.float32), dataOffset: uOff), file: file, baseOffset: 0),
            TensorPlacement(
                descriptor: try TensorDescriptor(
                    name: "blk.0.ffn_down_exps.weight", shape: TensorShape([inter, hidden, experts]),
                    quantisation: .none(.float32), dataOffset: dOff), file: file, baseOffset: 0)
        ]
        let weights = ModelWeights(
            format: "gguf", sourcePath: tempURL.path, architecture: arch,
            tokenizer: .none, metadata: ModelMetadata(), placements: placements)
        let moe = try #require(MoELayerTensorNames.resolve(layer: 0, in: weights))
        let bank = try #require(try TieredExpertBank.build(for: weights, budgetBytes: 4096))

        let xView = try TensorView(
            descriptor: TensorDescriptor(
                name: "x", shape: TensorShape([hidden, tokens]), quantisation: .none(.float32), dataOffset: 0),
            bytes: f32(hidden * tokens, seed: 9))
        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let ref =
            try QwenMoEFeedForward.forward(
                input: xView, weights: try moe.buildWeights(from: weights), topK: topK, dispatcher: dispatcher
            )
            .toFloat32Array()
        let tiered =
            try QwenMoEFeedForward.forward(
                input: xView, weights: try moe.buildTieredWeights(from: weights, layerIndex: 0, expertBank: bank),
                topK: topK, dispatcher: dispatcher
            )
            .toFloat32Array()
        #expect(tiered == ref)
        #expect(bank.stats().bytesStreamedFromDisk > 0)
    }
}
