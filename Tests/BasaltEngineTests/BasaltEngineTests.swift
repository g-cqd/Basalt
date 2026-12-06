import BasaltCore
import Foundation
import Synchronization
import Testing

@testable import BasaltEngine

@Suite("BasaltEngine In-Process Embedding (R1-R5)")
struct BasaltEngineTests {
    @Test("EngineError provides user-facing localized descriptions")
    func engineErrorLocalizedDescription() {
        let err = EngineError.cacheCapacityExceeded(requested: 9000, capacity: 4096)
        #expect(err.errorDescription?.contains("9000") == true)
        #expect(err.errorDescription?.contains("4096") == true)
        #expect(EngineError.noTokenAllowed.localizedDescription.contains("valid token"))
    }

    @Test("continueFinalMessage leaves the final assistant turn open across every template family")
    func continueFinalMessageAcrossTemplates() throws {
        // 1. Gemma 4
        var g4Meta = ModelMetadata()
        g4Meta["tokenizer.ggml.model"] = .string("gemma4")
        g4Meta["tokenizer.ggml.add_space_prefix"] = .boolean(false)
        g4Meta["tokenizer.ggml.bos_token_id"] = .integer(2)
        g4Meta["tokenizer.ggml.eos_token_id"] = .integer(1)
        g4Meta["tokenizer.ggml.tokens"] = .array([
            .string("<pad>"), .string("<eos>"), .string("<bos>"),
            .string("<|turn>"), .string("<turn|>"),
            .string("user"), .string("model"), .string("\n"),
            .string("Hi"), .string("Sure")
        ])
        let g4 = try GGUFTokenizer(metadata: g4Meta)
        #expect(g4.chatTemplateFamily == "gemma4")
        let g4Open = g4.formatChat(
            [("user", "Hi"), ("assistant", "Sure")], continueFinalMessage: true)
        // <bos> <|turn> user \n Hi <turn|> \n <|turn> model \n Sure (no trailing <turn|> or new turn!)
        #expect(g4Open == [2, 3, 5, 7, 8, 4, 7, 3, 6, 7, 9])

        // 2. Gemma 2/3
        var g23Meta = ModelMetadata()
        g23Meta["tokenizer.ggml.model"] = .string("gemma")
        g23Meta["tokenizer.ggml.add_space_prefix"] = .boolean(false)
        g23Meta["tokenizer.ggml.bos_token_id"] = .integer(2)
        g23Meta["tokenizer.ggml.eos_token_id"] = .integer(1)
        g23Meta["tokenizer.ggml.tokens"] = .array([
            .string("<pad>"), .string("<eos>"), .string("<bos>"),
            .string("<start_of_turn>"), .string("<end_of_turn>"),
            .string("user"), .string("model"), .string("\n"),
            .string("Hi"), .string("Sure")
        ])
        let g23 = try GGUFTokenizer(metadata: g23Meta)
        #expect(g23.chatTemplateFamily == "gemma")
        let g23Open = g23.formatChat(
            [("user", "Hi"), ("assistant", "Sure")], continueFinalMessage: true)
        #expect(g23Open == [2, 3, 5, 7, 8, 4, 7, 3, 6, 7, 9])

        // 3. ChatML (Qwen / SmolLM)
        var chatMLMeta = ModelMetadata()
        chatMLMeta["tokenizer.ggml.model"] = .string("llama")
        chatMLMeta["tokenizer.ggml.add_space_prefix"] = .boolean(false)
        chatMLMeta["tokenizer.ggml.tokens"] = .array([
            .string("<|im_start|>"), .string("<|im_end|>"),
            .string("user"), .string("assistant"), .string("\n"),
            .string("Hi"), .string("Sure")
        ])
        let chatML = try GGUFTokenizer(metadata: chatMLMeta)
        #expect(chatML.chatTemplateFamily == "chatml")
        let cmOpen = chatML.formatChat(
            [("user", "Hi"), ("assistant", "Sure")], continueFinalMessage: true)
        // <|im_start|> user \n Hi <|im_end|> \n <|im_start|> assistant \n Sure
        #expect(cmOpen == [0, 2, 4, 5, 1, 4, 0, 3, 4, 6])

        // 4. Llama 3
        var l3Meta = ModelMetadata()
        l3Meta["tokenizer.ggml.model"] = .string("llama")
        l3Meta["tokenizer.ggml.add_space_prefix"] = .boolean(false)
        l3Meta["tokenizer.ggml.bos_token_id"] = .integer(0)
        l3Meta["tokenizer.ggml.tokens"] = .array([
            .string("<|begin_of_text|>"), .string("<|start_header_id|>"),
            .string("<|end_header_id|>"), .string("<|eot_id|>"),
            .string("user"), .string("assistant"), .string("\n\n"),
            .string("Hi"), .string("Sure")
        ])
        let l3 = try GGUFTokenizer(metadata: l3Meta)
        #expect(l3.chatTemplateFamily == "llama3")
        let l3Open = l3.formatChat(
            [("user", "Hi"), ("assistant", "Sure")], continueFinalMessage: true)
        // <bos> <start_hdr> user <end_hdr> \n\n Hi <eot> <start_hdr> assistant <end_hdr> \n\n Sure
        #expect(l3Open == [0, 1, 4, 2, 6, 7, 3, 1, 5, 2, 6, 8])
    }

    @Test("SamplingDefaults applies documented cutoffs when omitted and honors explicit overrides")
    func samplingDefaultsResolution() {
        let standard = SamplingDefaults.standard
        #expect(standard.topK == 40)
        #expect(standard.topP == 0.95)
        #expect(standard.minP == 0.05)

        let gemma = SamplingDefaults.recommended(forArchitecture: "gemma4")
        #expect(gemma.topK == 64)
        #expect(gemma.topP == 0.95)
        #expect(gemma.minP == 0.05)

        // Omitted fields inherit defaults; explicit values override; 0 / 1.0 disable a filter.
        let inherited = gemma.resolve(topK: nil, topP: nil, minP: nil)
        #expect(inherited.topK == 64)
        #expect(inherited.topP == 0.95)
        #expect(inherited.minP == 0.05)

        let overridden = gemma.resolve(topK: 10, topP: 1.0, minP: 0.0)
        #expect(overridden.topK == 10)
        #expect(overridden.topP == nil)
        #expect(overridden.minP == nil)
    }

    @Test("Incremental UTF-8 decoding holds split multi-byte emojis until complete")
    func utf8SafeStreamingDecode() throws {
        var meta = ModelMetadata()
        meta["tokenizer.ggml.model"] = .string("llama")
        meta["tokenizer.ggml.add_space_prefix"] = .boolean(false)
        // Rocket emoji U+1F680 = F0 9F 9A 80 split across two tokens
        meta["tokenizer.ggml.tokens"] = .array([
            .string("<0xF0>"), .string("<0x9F>"), .string("<0x9A>"), .string("<0x80>")
        ])
        let tok = try GGUFTokenizer(metadata: meta)
        var raw = ""
        var pending: [UInt8] = []
        var emitted: [Int] = []
        let r0 = BasaltEngineSession.processEmittedToken(
            0, tokenizer: tok, stopStrings: [], rawAccumulated: &raw,
            pendingUTF8: &pending, emittedTokens: &emitted)
        let r1 = BasaltEngineSession.processEmittedToken(
            1, tokenizer: tok, stopStrings: [], rawAccumulated: &raw,
            pendingUTF8: &pending, emittedTokens: &emitted)
        let r2 = BasaltEngineSession.processEmittedToken(
            2, tokenizer: tok, stopStrings: [], rawAccumulated: &raw,
            pendingUTF8: &pending, emittedTokens: &emitted)
        let r3 = BasaltEngineSession.processEmittedToken(
            3, tokenizer: tok, stopStrings: [], rawAccumulated: &raw,
            pendingUTF8: &pending, emittedTokens: &emitted)
        #expect(r0.piece.isEmpty)
        #expect(r1.piece.isEmpty)
        #expect(r2.piece.isEmpty)
        #expect(r3.piece == "🚀")
    }

    @Test("HuggingFaceModelPuller checksum helper and quantisation parser work offline")
    func pullerOfflineHelpers() throws {
        #expect(HuggingFaceModelPuller.inferQuantisation(from: "gemma-4-E4B-it-Q4_K_M.gguf") == "Q4_K_M")
        #expect(HuggingFaceModelPuller.inferQuantisation(from: "SmolLM2-135M-Q8_0.gguf") == "Q8_0")

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-sha-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data("hello basalt".utf8).write(to: tmp)
        let digest = try HuggingFaceModelPuller.computeSHA256(of: tmp)
        #expect(digest.count == 64)
        #expect(digest == "a1dd0cbdf338cd988c3ae904c1ec055ff8fbf1df291101f3864a6d33f6787a35")
    }

    @Test(
        "ModelInfo reads GGUF header metadata & memory estimates without loading weights, and session reports load phases + unload()"
    )
    func modelInfoAndInProcessSessionLifecycle() async throws {
        let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
        guard FileManager.default.fileExists(atPath: modelPath) else { return }
        let url = URL(fileURLWithPath: modelPath)

        // R2: Header-only ModelInfo + memory estimate
        let info = try ModelInfo.read(url: url)
        #expect(info.architecture == "llama")
        #expect(info.layerCount == 30)
        #expect(info.parameterCount > 100_000_000)
        #expect(info.fileSizeBytes > 50_000_000)
        #expect(info.chatTemplateFamily == "chatml")
        let mem = info.estimatedMemory(contextCapacity: 4096, kvCachePrecision: .float16, slotCount: 2)
        #expect(mem.weightBytes == info.fileSizeBytes)
        #expect(mem.kvCacheBytesTotal == mem.kvCacheBytesPerSlot * 2)
        #expect(mem.totalBytes > mem.weightBytes)

        // R1 + R2: Load with progress phases, stream with continueFinalMessage, and unload()
        let recorded = PhaseRecorder()
        let session = try await BasaltEngineSession(
            modelURL: url, contextCapacity: 256, slotCount: 1, acceleratorMode: .metal,
            progress: { phase in recorded.append(phase) })
        let phases = recorded.phases()
        #expect(phases.contains(.mappingWeights))
        #expect(phases.contains(.loadingTokenizer))
        #expect(phases.contains(.compilingDecode))
        #expect(phases.last == .ready)
        #expect(session.modelInfo.architecture == info.architecture)
        #expect(session.effectiveAccelerator == "metal" || session.effectiveAccelerator == "cpu")

        var text = ""
        for try await event in session.stream(
            ChatGenerationRequest(
                messages: [
                    (role: "user", content: "Count from 1 to 5."),
                    (role: "assistant", content: "1, 2, ")
                ],
                maxTokens: 8, temperature: 0.0, continueFinalMessage: true))
        {
            text += event.piece
        }
        #expect(!text.isEmpty)

        // Unload releases caches and refuses subsequent requests cleanly
        await session.unload()
        #expect(await session.activeSlotCount == 0)
        do {
            _ = try await session.generate(ChatGenerationRequest(messages: [("user", "hi")], maxTokens: 4))
            Issue.record("Expected unloaded session to throw")
        } catch {
            #expect(error.localizedDescription.contains("unloaded"))
        }
    }
}

private final class PhaseRecorder: Sendable {
    private let state = Mutex<[EngineLoadPhase]>([])

    func append(_ phase: EngineLoadPhase) {
        state.withLock { $0.append(phase) }
    }

    func phases() -> [EngineLoadPhase] {
        state.withLock { $0 }
    }
}
