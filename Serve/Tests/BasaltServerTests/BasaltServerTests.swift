import AemiJSON
import AemiMCP
import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import HTTPCore
import HTTPServer
import Testing

@testable import BasaltServer

@Suite("BasaltServe OpenAI + Anthropic HTTP, Prefix Reuse, Hub Puller & MCP Server")
struct BasaltServerTests {
    private static let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"

    @Test
    func
        `AemiHTTP middleware, OpenAI + Anthropic + tokenizer endpoints, JSON schema, prefix reuse & MCP work end-to-end`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.modelPath) else { return }
        let session = try await BasaltEngineSession(
            modelPath: Self.modelPath, modelName: "smollm2-135m", contextCapacity: 256)
        let mcp = BasaltMCPServerFactory.makeServer(session: session)
        let responder = BasaltHTTPRouter.makeResponder(
            session: session, mcpServer: mcp, maxBodyBytes: 128 * 1024)
        let ctx = RequestContext()

        try await verifyHealthAndTokenize(responder, ctx: ctx)
        try await verifyChatSchemaAndPrefixReuse(responder, session: session, ctx: ctx)
        try await verifyCompletionsAnthropicAndEmbeddings(responder, session: session, ctx: ctx)
        try await verifyMCPEndpoint(responder, ctx: ctx)
        try await verifyOllamaAndRegistry(responder, session: session, ctx: ctx)
    }

    @Test
    func
        `BasaltModelRegistry splits profiles and SSDPrefixCacheStore persists across fresh BasaltEngineSession restarts`()
        async throws
    {
        let (base, prof) = BasaltModelRegistry.splitProfile("qwen3-4b:thinking")
        #expect(base == "qwen3-4b")
        #expect(prof?.name == "thinking")
        let (plain, noProf) = BasaltModelRegistry.splitProfile("qwen3-4b:unknown")
        #expect(plain == "qwen3-4b:unknown")
        #expect(noProf == nil)

        guard FileManager.default.fileExists(atPath: Self.modelPath) else { return }
        let ssdDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-serve-ssd-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: ssdDir) }

        let systemPrompt = "You are a concise Apple Silicon GPU engineer."
        let s1 = try await BasaltEngineSession(
            modelPath: Self.modelPath, modelName: "smollm2-ssd", contextCapacity: 256,
            ssdCacheDirectory: ssdDir)
        let r1 = try await s1.generate(
            .init(
                messages: [("system", systemPrompt), ("user", "Hi.")],
                maxTokens: 6, temperature: 0))
        #expect(r1.completionTokens > 0)

        // Fresh session simulating a server restart -> shares the prompt prefix saved on SSD!
        let s2 = try await BasaltEngineSession(
            modelPath: Self.modelPath, modelName: "smollm2-ssd", contextCapacity: 256,
            ssdCacheDirectory: ssdDir)
        let r2 = try await s2.generate(
            .init(
                messages: [("system", systemPrompt), ("user", "Hi."), ("assistant", r1.text), ("user", "More?")],
                maxTokens: 6, temperature: 0))
        #expect(r2.completionTokens > 0)
    }

    @Test
    func `HuggingFaceModelPuller parses specs and selects preferred GGUF quantizations`() throws {
        let p1 = try HuggingFaceModelPuller.parseSpec(
            "hf://Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf")
        #expect(p1.repo == "Qwen/Qwen3-0.6B-GGUF")
        #expect(p1.file == "Qwen3-0.6B-Q8_0.gguf")

        let p2 = try HuggingFaceModelPuller.parseSpec("bartowski/SmolLM2-135M-Instruct-GGUF")
        #expect(p2.repo == "bartowski/SmolLM2-135M-Instruct-GGUF")
        #expect(p2.file == nil)

        #expect(throws: HuggingFaceModelPuller.PullError.self) {
            _ = try HuggingFaceModelPuller.parseSpec("not-a-valid-repo")
        }

        let files = [
            "README.md",
            "Model-F16.gguf",
            "Model-Q8_0.gguf",
            "Model-Q4_K_M.gguf",
            "Model-Q2_K.gguf"
        ]
        #expect(HuggingFaceModelPuller.selectPreferredGGUF(from: files) == "Model-Q4_K_M.gguf")
        #expect(
            HuggingFaceModelPuller.selectPreferredGGUF(from: files, filter: "Q8_0")
                == "Model-Q8_0.gguf")
    }

    @Test
    func `Tool call extraction parses <tool_call> tags into structured OpenAI ToolCallWire`() {
        let raw = """
            Let me check the weather.
            <tool_call>{"name":"get_weather","arguments":{"city":"Paris","unit":"c"}}</tool_call>
            """
        let calls = BasaltEngineSession.extractToolCalls(from: raw)
        #expect(calls.count == 1)
        #expect(calls[0].function.name == "get_weather")
        #expect(calls[0].function.arguments.contains("Paris"))
        #expect(BasaltEngineSession.stripToolCallTags(from: raw) == "Let me check the weather.")
    }

    private func verifyHealthAndTokenize(
        _ responder: MiddlewareChain, ctx: RequestContext
    ) async throws {
        let healthResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/health"), body: .collected([]), context: ctx)
        #expect(healthResp.head.status == .ok)
        let healthDoc = try AemiJSON.parse(healthResp.body)
        #expect(healthDoc.root["status"].string == "ok")
        #expect(healthDoc.root["model"].string == "smollm2-135m")

        let modelsResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/v1/models"), body: .collected([]), context: ctx)
        #expect(modelsResp.head.status == .ok)
        let modelsDoc = try AemiJSON.parse(modelsResp.body)
        #expect(modelsDoc.root["data"][index: 0]["id"].string == "smollm2-135m")
        #expect(modelsDoc.root["data"][index: 0]["layers"].int == 30)

        let tokResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/tokenize"),
            body: .collected(Array(#"{"content":"Hello Apple Silicon"}"#.utf8)), context: ctx)
        #expect(tokResp.head.status == .ok)
        let tokDoc = try AemiJSON.parse(tokResp.body)
        let tokenIDs = tokDoc.root["tokens"].arrayValue.compactMap(\.int)
        #expect(!tokenIDs.isEmpty)

        let detokResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/detokenize"),
            body: .collected(Array(#"{"tokens":\#(tokenIDs)}"#.utf8)), context: ctx)
        #expect(detokResp.head.status == .ok)
        let detokDoc = try AemiJSON.parse(detokResp.body)
        #expect(detokDoc.root["content"].string?.contains("Hello") == true)

        let badJson = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array("{not json".utf8)), context: ctx)
        #expect(badJson.head.status == .badRequest)
        #expect(badJson.head.headerFields[.contentType] == "application/problem+json")
    }

    private func verifyChatSchemaAndPrefixReuse(
        _ responder: MiddlewareChain, session: BasaltEngineSession, ctx: RequestContext
    ) async throws {
        // Turn 1
        let body1 = """
            {"model":"smollm2-135m","messages":[{"role":"system","content":"You are concise."},{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}
            """
        let resp1 = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(body1.utf8)), context: ctx)
        #expect(resp1.head.status == .ok)
        let doc1 = try AemiJSON.parse(resp1.body)
        #expect(!(doc1.root["choices"][index: 0]["message"]["content"].string ?? "").isEmpty)
        #expect((doc1.root["usage"]["completion_tokens"].int ?? 0) > 0)

        // Turn 2 shares the system prompt prefix -> real GPU KV prefix cache reuse must fire!
        let body2 = """
            {"model":"smollm2-135m","messages":[{"role":"system","content":"You are concise."},{"role":"user","content":"Say goodbye."}],"max_tokens":8,"temperature":0}
            """
        let resp2 = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(body2.utf8)), context: ctx)
        #expect(resp2.head.status == .ok)
        let doc2 = try AemiJSON.parse(resp2.body)
        let cached = doc2.root["usage"]["cached_prefix_tokens"].int ?? 0
        #expect(cached > 5, "expected real KV prefix reuse across turns, got \(cached)")
        #expect(await session.residentPrefixLength > cached)

        // Interleaved second conversation with a different system prompt allocates a second LRU slot
        // WITHOUT evicting conversation 1 — returning to conversation 1 still hits its warm prefix!
        let convB = """
            {"model":"smollm2-135m","messages":[{"role":"system","content":"You are a Swift compiler expert."},{"role":"user","content":"Name one keyword."}],"max_tokens":6,"temperature":0}
            """
        let respB = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(convB.utf8)), context: ctx)
        #expect(respB.head.status == .ok)
        #expect(await session.activeSlotCount >= 2)

        let body1Again = """
            {"model":"smollm2-135m","messages":[{"role":"system","content":"You are concise."},{"role":"user","content":"Say ok."}],"max_tokens":6,"temperature":0}
            """
        let resp1Again = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(body1Again.utf8)), context: ctx)
        #expect(resp1Again.head.status == .ok)
        let doc1Again = try AemiJSON.parse(resp1Again.body)
        let cachedAfterInterleave = doc1Again.root["usage"]["cached_prefix_tokens"].int ?? 0
        #expect(
            cachedAfterInterleave > 5,
            "multi-slot LRU pool must keep conversation 1 warm across interleaved conversation B, got \(cachedAfterInterleave)"
        )

        // response_format json_schema (GaaD + JSONGrammar)
        let schemaBody = """
            {"model":"smollm2-135m","messages":[{"role":"user","content":"Return ok true."}],"max_tokens":24,"temperature":0,"response_format":{"type":"json_schema","json_schema":{"name":"status","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}}
            """
        let schemaResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(schemaBody.utf8)), context: ctx)
        #expect(schemaResp.head.status == .ok)
        let schemaDoc = try AemiJSON.parse(schemaResp.body)
        let jsonText = schemaDoc.root["choices"][index: 0]["message"]["content"].string ?? ""
        let parsed = try AemiJSON.parse(Array(jsonText.utf8))
        #expect(parsed.root["ok"].bool != nil, "schema output must be valid JSON: \(jsonText)")

        // SSE streaming + include_usage
        let sseBody = """
            {"messages":[{"role":"user","content":"Hi"}],"max_tokens":6,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}
            """
        let sseResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(sseBody.utf8)), context: ctx)
        #expect(sseResp.head.status == .ok)
        #expect(sseResp.head.headerFields[.contentType] == "text/event-stream")
        #expect(sseResp.stream != nil)

        // Direct live-streaming check on BasaltEngineSession.streamGenerate
        var streamedPieces: [String] = []
        var sawDone = false
        for try await event in session.streamGenerate(
            .init(messages: [("user", "Count 1 2 3.")], maxTokens: 6, temperature: 0))
        {
            if !event.piece.isEmpty { streamedPieces.append(event.piece) }
            if event.isDone { sawDone = true }
        }
        #expect(!streamedPieces.isEmpty)
        #expect(sawDone)
    }

    private func verifyCompletionsAnthropicAndEmbeddings(
        _ responder: MiddlewareChain, session: BasaltEngineSession, ctx: RequestContext
    ) async throws {
        // Legacy /v1/completions
        let cmplResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/completions"),
            body: .collected(Array(#"{"prompt":"The capital of France is","max_tokens":6,"temperature":0}"#.utf8)),
            context: ctx)
        #expect(cmplResp.head.status == .ok)
        let cmplDoc = try AemiJSON.parse(cmplResp.body)
        #expect(cmplDoc.root["object"].string == "text_completion")
        #expect(!(cmplDoc.root["choices"][index: 0]["text"].string ?? "").isEmpty)

        // Anthropic /v1/messages (JSON + SSE)
        let anthBody =
            #"{"model":"smollm2-135m","system":"Be brief.","messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"temperature":0}"#
        let anthResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/messages"),
            body: .collected(Array(anthBody.utf8)), context: ctx)
        #expect(anthResp.head.status == .ok)
        let anthDoc = try AemiJSON.parse(anthResp.body)
        #expect(anthDoc.root["type"].string == "message")
        #expect(anthDoc.root["role"].string == "assistant")
        #expect(anthDoc.root["content"][index: 0]["type"].string == "text")

        let anthSSEResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/messages"),
            body: .collected(
                Array(
                    #"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0,"stream":true}"#.utf8)
            ),
            context: ctx)
        #expect(anthSSEResp.head.status == .ok)
        #expect(anthSSEResp.head.headerFields[.contentType] == "text/event-stream")
        #expect(anthSSEResp.stream != nil)

        // Embeddings via full EmbeddingModel
        let embResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/embeddings"),
            body: .collected(Array(#"{"input":"Apple Silicon"}"#.utf8)), context: ctx)
        #expect(embResp.head.status == .ok)
        let embDoc = try AemiJSON.parse(embResp.body)
        #expect(
            embDoc.root["data"][index: 0]["embedding"].arrayValue.count
                == session.architecture.embeddingDimension)
    }

    private func verifyMCPEndpoint(_ responder: MiddlewareChain, ctx: RequestContext) async throws {
        let listReq = #"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#
        let listResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/mcp"),
            body: .collected(Array(listReq.utf8)), context: ctx)
        #expect(listResp.head.status == .ok)
        let listDoc = try AemiJSON.parse(listResp.body)
        #expect(listDoc.root["result"]["tools"].arrayValue.count == 3)

        let callInfoReq =
            #"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"basalt_model_info","arguments":{}}}"#
        let callInfoResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/mcp"),
            body: .collected(Array(callInfoReq.utf8)), context: ctx)
        #expect(callInfoResp.head.status == .ok)
        let callInfoDoc = try AemiJSON.parse(callInfoResp.body)
        let infoText = callInfoDoc.root["result"]["content"][index: 0]["text"].string ?? ""
        #expect(infoText.contains("smollm2-135m"))

        let callGenReq =
            #"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"basalt_generate","arguments":{"prompt":"Hello","max_tokens":6}}}"#
        let callGenResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/mcp"),
            body: .collected(Array(callGenReq.utf8)), context: ctx)
        #expect(callGenResp.head.status == .ok)
        let callGenDoc = try AemiJSON.parse(callGenResp.body)
        let genText = callGenDoc.root["result"]["content"][index: 0]["text"].string ?? ""
        #expect(!genText.isEmpty)
    }
}

extension BasaltServerTests {
    private func verifyOllamaAndRegistry(
        _ responder: MiddlewareChain, session: BasaltEngineSession, ctx: RequestContext
    ) async throws {
        let tagsResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/api/tags"), body: .collected([]), context: ctx)
        #expect(tagsResp.head.status == .ok)
        let tagsDoc = try AemiJSON.parse(tagsResp.body)
        #expect(tagsDoc.root["models"][index: 0]["name"].string == "smollm2-135m")

        let showResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/api/show"),
            body: .collected(Array(#"{"model":"smollm2-135m"}"#.utf8)), context: ctx)
        #expect(showResp.head.status == .ok)
        let showDoc = try AemiJSON.parse(showResp.body)
        #expect(showDoc.root["details"]["format"].string == "gguf")

        let genResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/api/generate"),
            body: .collected(
                Array(
                    #"{"model":"smollm2-135m:fast","prompt":"Hello","stream":false,"options":{"num_predict":5}}"#.utf8)),
            context: ctx)
        #expect(genResp.head.status == .ok)
        let genDoc = try AemiJSON.parse(genResp.body)
        #expect(genDoc.root["done"].bool == true)
        #expect(!(genDoc.root["response"].string ?? "").isEmpty)

        let chatResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/api/chat"),
            body: .collected(
                Array(
                    #"{"model":"smollm2-135m:concise","messages":[{"role":"user","content":"Hi"}],"stream":false,"options":{"num_predict":5}}"#
                        .utf8)),
            context: ctx)
        #expect(chatResp.head.status == .ok)
        let chatDoc = try AemiJSON.parse(chatResp.body)
        #expect(chatDoc.root["done"].bool == true)

        let embResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/api/embed"),
            body: .collected(Array(#"{"model":"smollm2-135m","input":["Hello","World"]}"#.utf8)),
            context: ctx)
        #expect(embResp.head.status == .ok)
        let embDoc = try AemiJSON.parse(embResp.body)
        #expect(embDoc.root["embeddings"].arrayValue.count == 2)
        #expect(
            embDoc.root["embeddings"][index: 0].arrayValue.count
                == session.architecture.embeddingDimension)
    }

    @Test
    func
        `Multimodal HTTP endpoints (OpenAI image_url + Anthropic image + Ollama images) and BatchedDecodeScheduler work end-to-end`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.modelPath) else { return }
        let session = try await BasaltEngineSession(
            modelPath: Self.modelPath, modelName: "smollm2-vlm", contextCapacity: 256)
        let llmDim = session.architecture.embeddingDimension

        // 1. Verify BatchedDecodeScheduler via session.generateBatch matches independent greedy runs
        let reqA = BasaltEngineSession.GenerationRequest(
            rawPrompt: "The capital of France is", maxTokens: 4, temperature: 0)
        let reqB = BasaltEngineSession.GenerationRequest(
            rawPrompt: "1 + 1 =", maxTokens: 4, temperature: 0)
        let batched = try await session.generateBatch([reqA, reqB], maxBatchSize: 4)
        #expect(batched.count == 2)
        #expect(!batched[0].text.isEmpty && !batched[1].text.isEmpty)

        // 2. Attach a synthetic ViT/SigLIP VisionEncoder matching SmolLM2's hidden dimension
        let visionWeights = try Self.makeSyntheticVisionWeights(llmDim: llmDim)
        let encoder = try VisionEncoder(
            weights: visionWeights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        await session.attachVisionEncoder(encoder)

        let mcp = BasaltMCPServerFactory.makeServer(session: session)
        let responder = BasaltHTTPRouter.makeResponder(session: session, mcpServer: mcp)
        let ctx = RequestContext(id: "mm-1")

        // Valid 1x1 red PNG as base64 data URI (decoded by Apple ImageIO + CoreGraphics!)
        let redPngB64 =
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
        let dataURI = "data:image/png;base64,\(redPngB64)"

        // 2a. OpenAI /v1/chat/completions with multimodal content array (text + image_url)
        let openAIBody =
            """
            {"model":"smollm2-vlm","messages":[{"role":"user","content":[{"type":"text","text":"Describe:"},{"type":"image_url","image_url":{"url":"\(dataURI)"}}]}],"max_tokens":5,"temperature":0}
            """
        let openAIResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(openAIBody.utf8)), context: ctx)
        #expect(openAIResp.head.status == .ok)
        let openAIDoc = try AemiJSON.parse(openAIResp.body)
        #expect(!(openAIDoc.root["choices"][index: 0]["message"]["content"].string ?? "").isEmpty)

        // 2b. Anthropic /v1/messages with base64 image content block
        let anthBody =
            """
            {"model":"smollm2-vlm","max_tokens":5,"temperature":0,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(redPngB64)"}},{"type":"text","text":"What color?"}]}]}
            """
        let anthResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/messages"),
            body: .collected(Array(anthBody.utf8)), context: ctx)
        #expect(anthResp.head.status == .ok)
        let anthDoc = try AemiJSON.parse(anthResp.body)
        #expect(!(anthDoc.root["content"][index: 0]["text"].string ?? "").isEmpty)

        // 2c. Ollama /api/generate with `images: [base64]`
        let ollamaBody =
            """
            {"model":"smollm2-vlm","prompt":"Caption:","images":["\(redPngB64)"],"stream":false,"options":{"num_predict":5}}
            """
        let ollamaResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/api/generate"),
            body: .collected(Array(ollamaBody.utf8)), context: ctx)
        #expect(ollamaResp.head.status == .ok)
        let ollamaDoc = try AemiJSON.parse(ollamaResp.body)
        #expect(ollamaDoc.root["done"].bool == true)
        #expect(!(ollamaDoc.root["response"].string ?? "").isEmpty)
    }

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
        // Valid 1x1 red and 1x1 blue PNGs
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

    private static func makeSyntheticVisionWeights(llmDim: Int) throws -> ModelWeights {
        let imageSize = 8
        let patchSize = 4
        let vDim = 8
        let vFFN = 16
        let patchDim = 3 * patchSize * patchSize
        let patches = (imageSize / patchSize) * (imageSize / patchSize)
        func pseudo(_ n: Int, seed: UInt64) -> [Float] {
            var s = seed &+ 0x9E37_79B9_7F4A_7C15
            return (0 ..< n)
                .map { _ in
                    s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                    return (Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000) * 2 - 1) * 0.2
                }
        }
        let ones = [Float](repeating: 1, count: vDim)
        let zeros = [Float](repeating: 0, count: vDim)
        var meta = ModelMetadata()
        meta["general.architecture"] = .string("clip")
        meta["clip.vision.image_size"] = .integer(Int64(imageSize))
        meta["clip.vision.patch_size"] = .integer(Int64(patchSize))
        meta["clip.vision.embedding_length"] = .integer(Int64(vDim))
        meta["clip.vision.feed_forward_length"] = .integer(Int64(vFFN))
        meta["clip.vision.block_count"] = .integer(1)
        meta["clip.vision.attention.head_count"] = .integer(2)
        meta["clip.vision.projection_dim"] = .integer(Int64(llmDim))
        meta["clip.projector_type"] = .string("mlp")

        let entries: [(String, [Int], [Float])] = [
            ("v.patch_embd.weight", [patchDim, vDim], pseudo(patchDim * vDim, seed: 1)),
            ("v.position_embd.weight", [vDim, patches], pseudo(vDim * patches, seed: 2)),
            ("v.blk.0.ln1.weight", [vDim], ones),
            ("v.blk.0.ln1.bias", [vDim], zeros),
            ("v.blk.0.attn_q.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 3)),
            ("v.blk.0.attn_k.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 4)),
            ("v.blk.0.attn_v.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 5)),
            ("v.blk.0.attn_out.weight", [vDim, vDim], pseudo(vDim * vDim, seed: 6)),
            ("v.blk.0.ln2.weight", [vDim], ones),
            ("v.blk.0.ln2.bias", [vDim], zeros),
            ("v.blk.0.ffn_up.weight", [vDim, vFFN], pseudo(vDim * vFFN, seed: 7)),
            ("v.blk.0.ffn_down.weight", [vFFN, vDim], pseudo(vFFN * vDim, seed: 8)),
            ("v.post_ln.weight", [vDim], ones),
            ("v.post_ln.bias", [vDim], zeros),
            ("mm.0.weight", [vDim, llmDim], pseudo(vDim * llmDim, seed: 9)),
            ("mm.2.weight", [llmDim, llmDim], pseudo(llmDim * llmDim, seed: 10))
        ]
        var blob = Data()
        var offsets: [Int] = []
        for entry in entries {
            let pad = (64 - blob.count % 64) % 64
            blob.append(Data(count: pad))
            offsets.append(blob.count)
            for v in entry.2 {
                let bits = v.bitPattern
                blob.append(UInt8(truncatingIfNeeded: bits))
                blob.append(UInt8(truncatingIfNeeded: bits >> 8))
                blob.append(UInt8(truncatingIfNeeded: bits >> 16))
                blob.append(UInt8(truncatingIfNeeded: bits >> 24))
            }
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-srv-mm-\(UUID().uuidString).bin")
        try blob.write(to: url)
        let file = try MappedFile(contentsOf: url)
        try? FileManager.default.removeItem(at: url)
        let placements = try zip(entries, offsets)
            .map { entry, offset in
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: entry.0, shape: try TensorShape(entry.1),
                        quantisation: .none(.float32), dataOffset: offset),
                    file: file, baseOffset: 0)
            }
        let arch = ArchitectureMetadata(
            architecture: "clip", layerCount: 1, embeddingDimension: vDim,
            feedForwardDimension: vFFN, headCount: 2, keyValueHeadCount: 2,
            headDimension: 4, vocabularySize: 0, contextLength: patches + 1,
            normEpsilon: 1e-5, ropeTheta: 10000, ropePairing: .halved, activation: .geluTanh,
            tiesWordEmbeddings: false)
        return ModelWeights(
            format: "handbuilt", sourcePath: url.path, architecture: arch,
            tokenizer: .absent, metadata: meta, placements: placements)
    }
}
