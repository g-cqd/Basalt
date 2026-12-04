import AemiJSONCore
import AemiMCP
import BasaltServer
import Foundation
import HTTPCore
import HTTPServer
import Testing

@Suite("BasaltServe OpenAI HTTP & MCP Server")
struct BasaltServerTests {
    private static let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"

    @Test func `AemiHTTP middleware chain, OpenAI endpoints (JSON + SSE), embeddings & MCP work end-to-end`()
        async throws
    {
        guard FileManager.default.fileExists(atPath: Self.modelPath) else { return }
        let session = try await BasaltEngineSession(
            modelPath: Self.modelPath, modelName: "smollm2-135m", contextCapacity: 256)
        let mcp = BasaltMCPServerFactory.makeServer(session: session)
        let responder = BasaltHTTPRouter.makeResponder(
            session: session, mcpServer: mcp, maxBodyBytes: 64 * 1024)
        let ctx = RequestContext()

        try await verifyHealthAndMiddleware(responder, ctx: ctx)
        try await verifyChatAndEmbeddings(responder, ctx: ctx)
        try await verifyMCPEndpoint(responder, ctx: ctx)
    }

    private func verifyHealthAndMiddleware(_ responder: MiddlewareChain, ctx: RequestContext) async throws {
        let healthResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/health"), body: .collected([]), context: ctx)
        #expect(healthResp.head.status == .ok)
        #expect(healthResp.head.headerFields[.xRequestID] != nil)
        #expect(healthResp.head.headerFields[.xContentTypeOptions] == "nosniff")
        #expect(healthResp.head.headerFields[.accessControlAllowOrigin] == "*")
        let healthDoc = try AemiJSON.parse(healthResp.body)
        #expect(healthDoc.root["status"].string == "ok")
        #expect(healthDoc.root["model"].string == "smollm2-135m")

        // Oversized body rejected by AemiHTTP's BodyLimitMiddleware with 413
        let huge = [UInt8](repeating: 0x20, count: 65 * 1024)
        let tooLarge = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(huge), context: ctx)
        #expect(tooLarge.head.status == .contentTooLarge)

        // Invalid JSON returns RFC 9457 application/problem+json via AemiHTTP's ServerResponse.problem
        let badJson = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array("{not json".utf8)), context: ctx)
        #expect(badJson.head.status == .badRequest)
        #expect(badJson.head.headerFields[.contentType] == "application/problem+json")

        let modelsResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/v1/models"), body: .collected([]), context: ctx)
        #expect(modelsResp.head.status == .ok)
        let modelsDoc = try AemiJSON.parse(modelsResp.body)
        #expect(modelsDoc.root["data"][index: 0]["id"].string == "smollm2-135m")
    }

    private func verifyChatAndEmbeddings(_ responder: MiddlewareChain, ctx: RequestContext) async throws {
        let chatBody = """
            {"model":"smollm2-135m","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}
            """
        let chatResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(chatBody.utf8)), context: ctx)
        #expect(chatResp.head.status == .ok)
        let chatDoc = try AemiJSON.parse(chatResp.body)
        let content = chatDoc.root["choices"][index: 0]["message"]["content"].string ?? ""
        #expect(!content.isEmpty)
        #expect((chatDoc.root["usage"]["completion_tokens"].int ?? 0) > 0)

        // Second request with same prompt reports cached_prefix_tokens > 0 via RadixPrefixCache
        let chatResp2 = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(chatBody.utf8)), context: ctx)
        let chatDoc2 = try AemiJSON.parse(chatResp2.body)
        #expect((chatDoc2.root["usage"]["cached_prefix_tokens"].int ?? 0) > 0)

        // SSE streaming via AemiHTTP ServerResponse.serverSentEvents
        let sseBody = """
            {"model":"smollm2-135m","messages":[{"role":"user","content":"Hi"}],"max_tokens":6,"stream":true}
            """
        let sseResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/chat/completions"),
            body: .collected(Array(sseBody.utf8)), context: ctx)
        #expect(sseResp.head.status == .ok)
        #expect(sseResp.head.headerFields[.contentType] == "text/event-stream")
        #expect(sseResp.stream != nil)

        // Embeddings
        let embResp = await responder.respond(
            to: HTTPRequest(method: .post, path: "/v1/embeddings"),
            body: .collected(Array(#"{"input":"Apple Silicon"}"#.utf8)), context: ctx)
        #expect(embResp.head.status == .ok)
        let embDoc = try AemiJSON.parse(embResp.body)
        #expect(embDoc.root["data"][index: 0]["embedding"].arrayValue.count == 256)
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
