import BasaltCore
import Foundation
import Testing

@testable import BasaltEngine

/// Deterministic `--fit` memory auto-sizing across Mac RAM tiers and live macOS memory-pressure idle-slot trimming.
@Suite("Memory auto-fit & pressure flexing", .serialized)
struct MemoryAutoFitAndPressureTests {
    private static func makeHybrid9BInfo() -> ModelInfo {
        ModelInfo(
            url: URL(fileURLWithPath: "/tmp/ornith.gguf"),
            name: "Ornith-1.5-9B",
            format: "GGUF",
            architecture: "qwen35",
            layerCount: 32,
            embeddingDimension: 4096,
            headCount: 32,
            keyValueHeadCount: 4,
            headDimension: 256,
            vocabularySize: 248_320,
            contextLength: 32_768,
            parameterCount: 9_000_000_000,
            quantisation: "Q4_K_M",
            chatTemplateFamily: "qwen",
            fileSizeBytes: 5_780_000_000,
            isHybrid: true,
            recommendedSampling: SamplingDefaults(),
            reasoningFormat: nil)
    }

    @Test func `auto-fit keeps model + KV within safe RAM budget across 16 GB and 32 GB Macs`() {
        let info = Self.makeHybrid9BInfo()

        let mac16 = MemoryAutoFit.recommend(
            info: info, physicalMemoryBytes: 16 << 30, kvPrecision: .float16)
        #expect(mac16.slotCount == 1)
        #expect(mac16.contextCapacity >= 8192)
        let est16 = info.estimatedMemory(
            contextCapacity: mac16.contextCapacity, kvCachePrecision: .float16, slotCount: mac16.slotCount)
        #expect(Int(est16.totalBytes) <= mac16.safeBudgetBytes)

        let mac32 = MemoryAutoFit.recommend(
            info: info, physicalMemoryBytes: 32 << 30, kvPrecision: .float16)
        #expect(mac32.slotCount == 4)
        #expect(mac32.contextCapacity == 32_768)

        // Explicit user pins are respected verbatim.
        let pinned = MemoryAutoFit.recommend(
            info: info, physicalMemoryBytes: 16 << 30, requestedCtx: 6144, requestedSlots: 2)
        #expect(pinned.contextCapacity == 6144 && pinned.slotCount == 2)
    }

    @Test func `memory pressure trims idle KV slots on warning and drops all idle slots on critical`() async throws {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }

        let session = try await BasaltEngineSession(
            modelPath: path, contextCapacity: 256, slotCount: 3, acceleratorMode: .metal)
        let prompts = ["Say one.", "Say two.", "Say three."]
        _ = try await session.generateBatch(
            prompts.map { ChatGenerationRequest(messages: [(role: "user", content: $0)], maxTokens: 4, temperature: 0) }
        )
        let before = await session.telemetry()
        #expect(before.slots.count == 3 && before.activeSlots == 0)

        let droppedWarn = await session.handleMemoryPressure(critical: false)
        #expect(droppedWarn == 2)
        let afterWarn = await session.telemetry()
        #expect(afterWarn.slots.count == 1 && afterWarn.memoryPressureEventsTotal == 1)

        let droppedCrit = await session.handleMemoryPressure(critical: true)
        #expect(droppedCrit == 1)
        let afterCrit = await session.telemetry()
        #expect(afterCrit.slots.isEmpty && afterCrit.memoryPressureEventsTotal == 2)

        let reply = try await session.generate(
            ChatGenerationRequest(messages: [(role: "user", content: "Say ok.")], maxTokens: 4, temperature: 0))
        #expect(!reply.text.isEmpty)
    }
}
