import BasaltServer
import Foundation
import Testing

@Suite("BasaltServe Live Multimodal & Heterogeneous ANE/Multiplexed Accelerators")
struct BasaltServerAcceleratorTests {
    @Test
    func `Live SmolVLM-256M-Instruct + real SigLIP mmproj GGUF accurately identifies red vs blue images`()
        async throws
    {
        let vlmPath = "/tmp/basalt-models/SmolVLM-256M-Instruct-Q8_0.gguf"
        let mmprojPath = "/tmp/basalt-models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: vlmPath),
            FileManager.default.fileExists(atPath: mmprojPath)
        else { return }

        let session = try await BasaltEngineSession(
            modelPath: vlmPath, modelName: "smolvlm-256m", mmprojPath: mmprojPath, contextCapacity: 512)
        let redPng =
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
        let bluePng =
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"

        let redRes = try await session.generate(
            .init(
                rawPrompt: "What is the main color in this image? Answer in one word.",
                maxTokens: 8, temperature: 0, imageSources: [redPng]))
        let blueRes = try await session.generate(
            .init(
                rawPrompt: "What is the main color in this image? Answer in one word.",
                maxTokens: 8, temperature: 0, imageSources: [bluePng]))
        #expect(redRes.text.lowercased().contains("red"), "Expected 'red', got: \(redRes.text)")
        #expect(blueRes.text.lowercased().contains("blue"), "Expected 'blue', got: \(blueRes.text)")
    }

    @Test
    func
        `BasaltEngineSession accelerator modes (ANE Killer Combo, Pure ANE, and channel-split) produce identical greedy tokens`()
        async throws
    {
        let f16Path = "/tmp/basalt-models/SmolLM2-135M-Instruct-f16.gguf"
        guard FileManager.default.fileExists(atPath: f16Path) else { return }

        let prompt = "The capital of France is Paris, and the capital of Germany is"
        let req = BasaltEngineSession.GenerationRequest(
            rawPrompt: prompt, maxTokens: 6, temperature: 0, speculate: false)

        let base = try await BasaltEngineSession(
            modelPath: f16Path, modelName: "smol-metal", contextCapacity: 256,
            acceleratorMode: .metal)
        let baseOut = try await base.generate(req)
        #expect(!baseOut.text.isEmpty)

        // Killer Combo (`--ane-hybrid`: full fused ANE prefill -> Compiled Metal Decode).
        // Scoped explicitly so ANE programs unload before compiling the next mode in the same test.
        do {
            let hybrid = try await BasaltEngineSession(
                modelPath: f16Path, modelName: "smol-ane-hybrid", contextCapacity: 256,
                acceleratorMode: .aneHybrid(chunkWidth: 32))
            #expect(hybrid.backendSummary.contains("ane-hybrid"))
            let hybridOut = try await hybrid.generate(req)
            #expect(hybridOut.text == baseOut.text)
        }

        // Pure ANE (`--ane`: 100% ANE prefill + S=1 ANE decode, 0% GPU)
        do {
            let pureANE = try await BasaltEngineSession(
                modelPath: f16Path, modelName: "smol-ane-pure", contextCapacity: 256,
                acceleratorMode: .ane(chunkWidth: 32))
            #expect(pureANE.backendSummary.contains("ane-full"))
            let pureOut = try await pureANE.generate(req)
            #expect(pureOut.text == baseOut.text)
        }

        // Auto-chunked ANE channel-split session (chunk=8 over a >8 token prompt)
        do {
            let split = try await BasaltEngineSession(
                modelPath: f16Path, modelName: "smol-split", contextCapacity: 256,
                acceleratorMode: .aneChannelSplit(aneShare: 0.625, chunkWidth: 8))
            #expect(split.backendSummary.contains("ane-split"))
            let splitOut = try await split.generate(req)
            #expect(splitOut.text == baseOut.text)
        }
    }
}
