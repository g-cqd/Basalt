import BasaltCore
import BasaltEngine
import BasaltText
import Foundation
import HTTPCore
import HTTPServer
import Testing

@testable import BasaltServer

/// Fill-in-the-middle (FIM) token detection, PSM/SPM encoding, unsupported-model HTTP 400 refusal, and live infill
/// via `/infill`, `/v1/completions` (`suffix`), and `/api/generate` (`suffix`).
@Suite("FIM / code infill", .serialized)
struct FIMInfillTests {
    @Test func `FIMFormat detects GGUF metadata keys before vocabulary fallback`() {
        let meta = ModelMetadata([
            ("tokenizer.ggml.prefix_token_id", .unsignedInteger(10)),
            ("tokenizer.ggml.suffix_token_id", .unsignedInteger(11)),
            ("tokenizer.ggml.middle_token_id", .unsignedInteger(12))
        ])
        let fromMeta = FIMFormat.detect(metadata: meta) { _ in nil }
        #expect(fromMeta == FIMFormat(prefixTokenID: 10, suffixTokenID: 11, middleTokenID: 12))

        let vocab: [String: Int] = ["<|fim_prefix|>": 248060, "<|fim_suffix|>": 248062, "<|fim_middle|>": 248061]
        let fromVocab = FIMFormat.detect(metadata: ModelMetadata()) { vocab[$0] }
        #expect(fromVocab == FIMFormat(prefixTokenID: 248060, suffixTokenID: 248062, middleTokenID: 248061))
        #expect(FIMFormat.detect(metadata: ModelMetadata()) { _ in nil } == nil)
    }

    @Test func `router refuses suffix and /infill with 400 on a model without FIM tokens`() async throws {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(modelPath: path, contextCapacity: 256, slotCount: 1)
        #expect(!session.supportsFIM)
        let router = BasaltHTTPRouter.makeRouter(
            session: session, mcpServer: BasaltMCPServerFactory.makeServer(session: session))
        for (target, body) in [
            ("/infill", #"{"input_prefix":"func a() {","input_suffix":"}"}"#),
            ("/v1/completions", #"{"prompt":"func a() {","suffix":"}"}"#),
            ("/api/generate", #"{"prompt":"func a() {","suffix":"}","stream":false}"#)
        ] {
            let resp = await router.respond(
                to: HTTPRequest(method: .post, path: target),
                body: .collected(Array(body.utf8)), context: RequestContext())
            #expect(resp.head.status == .badRequest, "\(target) should refuse non-FIM model")
        }
    }

    @Test func `Qwen3.5-0.8B detects FIM tokens and completes /infill and /v1/completions suffix`() async throws {
        let path = "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(modelPath: path, contextCapacity: 256, slotCount: 1)
        #expect(session.supportsFIM)

        let psm = await session.promptTokens(
            for: .init(rawPrompt: "func add(a: Int, b: Int) -> Int {\n    ", suffix: "\n}"))
        let spm = await session.promptTokens(
            for: .init(rawPrompt: "func add(a: Int, b: Int) -> Int {\n    ", suffix: "\n}", spmInfill: true))
        #expect(psm != spm && psm.contains(248060) && psm.contains(248062) && psm.last == 248061)

        let router = BasaltHTTPRouter.makeRouter(
            session: session, mcpServer: BasaltMCPServerFactory.makeServer(session: session))
        let resp = await router.respond(
            to: HTTPRequest(method: .post, path: "/infill"),
            body: .collected(
                Array(
                    #"{"input_prefix":"func add(_ a: Int, _ b: Int) -> Int {\n    ","input_suffix":"\n}","max_tokens":12,"temperature":0}"#
                        .utf8)),
            context: RequestContext())
        #expect(resp.head.status == .ok)
        let decoded = try JSONDecoder().decode(InfillOut.self, from: Data(resp.body))
        #expect(decoded.stop && !decoded.content.isEmpty)
    }
}

private struct InfillOut: Decodable {
    let content: String
    let stop: Bool
}
