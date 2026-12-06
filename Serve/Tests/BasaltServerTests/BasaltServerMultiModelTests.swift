import BasaltCore
import Foundation
import Testing

@testable import BasaltServer

@Suite("BasaltServe Multi-Architecture Serving (Gemma 4, Qwen 3.5 Hybrid & HuggingFace Tokenizers)")
struct BasaltServerMultiModelTests {
    @Test
    func `GGUFTokenizer formats Gemma 4, Gemma 2/3, Llama 3 chat turns and loads HuggingFace tokenizer.json`()
        throws
    {
        var gemma4Meta = ModelMetadata()
        gemma4Meta["tokenizer.ggml.model"] = .string("gemma4")
        gemma4Meta["tokenizer.ggml.add_space_prefix"] = .boolean(false)
        gemma4Meta["tokenizer.ggml.bos_token_id"] = .integer(2)
        gemma4Meta["tokenizer.ggml.eos_token_id"] = .integer(1)
        gemma4Meta["tokenizer.ggml.tokens"] = .array([
            .string("<pad>"), .string("<eos>"), .string("<bos>"),
            .string("<|turn>"), .string("<turn|>"),
            .string("user"), .string("model"), .string("\n"), .string("Hi")
        ])
        let g4 = try GGUFTokenizer(metadata: gemma4Meta)
        #expect(g4.stopTokens.contains(1))
        #expect(g4.stopTokens.contains(4))
        let g4IDs = g4.formatChat([("user", "Hi")])
        // <bos> <|turn> user \n Hi <turn|> \n <|turn> model \n
        #expect(g4IDs == [2, 3, 5, 7, 8, 4, 7, 3, 6, 7])
        // add_space_prefix == false must NOT prepend a space on encode or strip on decode.
        #expect(g4.encode("Hi") == [8])
        #expect(g4.decode([8]) == "Hi")

        // Sidecar HuggingFace/MLX tokenizer.json loading (without swift-transformers)
        let tmpTok = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-hf-tok-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpTok) }
        let hfJSON = #"""
            {
              "model": {
                "vocab": { "hello": 0, "Ġworld": 1, "<|im_start|>": 2, "<|im_end|>": 3 },
                "merges": []
              },
              "added_tokens": [
                { "id": 2, "content": "<|im_start|>", "special": true },
                { "id": 3, "content": "<|im_end|>", "special": true }
              ],
              "decoder": { "type": "ByteLevel" }
            }
            """#
        try hfJSON.write(to: tmpTok, atomically: true, encoding: .utf8)
        let hfTok = try GGUFTokenizer(huggingFaceTokenizerFile: tmpTok)
        #expect(hfTok.vocabularySize == 4)
        #expect(hfTok.stopTokens.contains(3))
        #expect(hfTok.tokenID(for: "<|im_start|>") == 2)
        #expect(hfTok.decode([0, 1]) == "hello world")
    }

    @Test
    func `BasaltEngineSession serves Gemma 4 and hybrid Qwen3.5 checkpoints with prefix reuse and embeddings`()
        async throws
    {
        let gemmaPath = "/tmp/basalt-models/gemma-4-E2B-it-Q4_0.gguf"
        if FileManager.default.fileExists(atPath: gemmaPath) {
            let session = try await BasaltEngineSession(
                modelPath: gemmaPath, modelName: "gemma4-e2b", contextCapacity: 256)
            let r1 = try await session.generate(
                .init(
                    messages: [("user", "What is the capital of France? Answer in one word.")],
                    maxTokens: 8, temperature: 0))
            #expect(r1.text.contains("Paris"))
            let r2 = try await session.generate(
                .init(
                    messages: [
                        ("user", "What is the capital of France? Answer in one word."),
                        ("assistant", r1.text),
                        ("user", "And Japan? Answer in one word.")
                    ],
                    maxTokens: 8, temperature: 0))
            #expect(r2.cachedPromptTokens > 0)
            #expect(r2.text.contains("Tokyo"))
            let (vec, toks) = try await session.embed("Paris")
            #expect(toks > 0)
            #expect(vec.count == session.architecture.embeddingDimension)
        }

        // Regression test for Issue #1 (F3 + F4 + F6): concurrent requests exceeding slotCount
        // queue cleanly without corrupting shared KV caches, and omitted seeds randomize.
        if FileManager.default.fileExists(atPath: gemmaPath) {
            let session = try await BasaltEngineSession(
                modelPath: gemmaPath, modelName: "gemma4-e2b", contextCapacity: 256, slotCount: 1)
            #expect(session.effectiveAcceleratorMode == "metal" || session.effectiveAcceleratorMode == "cpu")
            let seeds = [
                BasaltHTTPRouter.resolveRequestSeed(nil),
                BasaltHTTPRouter.resolveRequestSeed(nil),
                BasaltHTTPRouter.resolveRequestSeed(nil)
            ]
            #expect(Set(seeds).count >= 2)
            #expect(BasaltHTTPRouter.resolveRequestSeed(42) == 42)

            let results = try await withThrowingTaskGroup(of: (Int, String).self) { group in
                for i in 1 ... 3 {
                    group.addTask {
                        let out = try await session.generate(
                            .init(
                                messages: [("user", "Say the number \(i) only.")],
                                maxTokens: 6, temperature: 0))
                        return (i, out.text)
                    }
                }
                var collected: [(Int, String)] = []
                for try await pair in group { collected.append(pair) }
                return collected
            }
            #expect(results.count == 3)
            for (_, txt) in results { #expect(!txt.isEmpty) }
        }

        let qwen35Path = "/tmp/basalt-models/Qwen3.5-4B-Q4_K_M.gguf"
        if FileManager.default.fileExists(atPath: qwen35Path) {
            let session = try await BasaltEngineSession(
                modelPath: qwen35Path, modelName: "qwen35-4b", contextCapacity: 256)
            let r = try await session.generate(
                .init(messages: [("user", "What is 2+2?")], maxTokens: 8, temperature: 0))
            #expect(r.completionTokens > 0)
            let (vec, toks) = try await session.embed("Paris")
            #expect(toks > 0)
            #expect(vec.count == session.architecture.embeddingDimension)
        }
    }
}
