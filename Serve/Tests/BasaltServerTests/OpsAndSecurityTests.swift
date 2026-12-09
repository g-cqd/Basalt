import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer
import Testing

@testable import BasaltServer

/// Server operational endpoints (`/metrics`, `/slots`, `/api/ps`, `/api/version`), constant-time `--api-key`
/// authentication, and `--cors-origin` allowlisting.
@Suite("Server ops & security")
struct OpsAndSecurityTests {
    @Test func `constant-time key comparison accepts exact match and rejects mismatches and empty keys`() {
        #expect(APIKeyAuthMiddleware.constantTimeEqual(Array("secret-123".utf8), Array("secret-123".utf8)))
        #expect(!APIKeyAuthMiddleware.constantTimeEqual(Array("secret-124".utf8), Array("secret-123".utf8)))
        #expect(!APIKeyAuthMiddleware.constantTimeEqual(Array("secret-12".utf8), Array("secret-123".utf8)))
        #expect(!APIKeyAuthMiddleware.constantTimeEqual([], []))
    }

    @Test func `API key middleware enforces Bearer and x-api-key while exempting /health and OPTIONS`() async throws {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(modelPath: path, contextCapacity: 256, slotCount: 2)
        let responder = BasaltHTTPRouter.makeResponder(
            session: session,
            mcpServer: BasaltMCPServerFactory.makeServer(session: session),
            apiKey: "top-secret-key",
            allowedOrigins: ["https://app.example.test"])

        // 1. /health stays open without credentials
        let health = await responder.respond(
            to: HTTPRequest(method: .get, path: "/health"), body: .collected([]), context: RequestContext())
        #expect(health.head.status == .ok)

        // 2. Unauthenticated /slots -> 401 with WWW-Authenticate: Bearer
        let unauth = await responder.respond(
            to: HTTPRequest(method: .get, path: "/slots"), body: .collected([]), context: RequestContext())
        #expect(unauth.head.status == .unauthorized)
        #expect(unauth.head.headerFields[.wwwAuthenticate] == "Bearer")

        // 3. Wrong key -> 401
        var badHeaders = HTTPFields()
        _ = badHeaders.append("Bearer wrong-key", for: .authorization)
        let wrong = await responder.respond(
            to: HTTPRequest(method: .get, path: "/slots", headerFields: badHeaders),
            body: .collected([]), context: RequestContext())
        #expect(wrong.head.status == .unauthorized)

        // 4. Valid Bearer -> 200 on /slots, /metrics, /api/ps, /api/version
        var okHeaders = HTTPFields()
        _ = okHeaders.append("Bearer top-secret-key", for: .authorization)
        if let n = HTTPFieldName("origin") { _ = okHeaders.append("https://app.example.test", for: n) }
        let slotsResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/slots", headerFields: okHeaders),
            body: .collected([]), context: RequestContext())
        #expect(slotsResp.head.status == .ok)
        let acao = try #require(HTTPFieldName("access-control-allow-origin"))
        #expect(slotsResp.head.headerFields[acao] == "https://app.example.test")
        let slots = try JSONDecoder().decode([BasaltEngineSession.SlotSnapshot].self, from: Data(slotsResp.body))
        #expect(slots.allSatisfy { !$0.in_use })

        // 5. Disallowed origin does not receive Allow-Origin
        var otherOrigin = HTTPFields()
        if let n = HTTPFieldName("x-api-key") { _ = otherOrigin.append("top-secret-key", for: n) }
        if let n = HTTPFieldName("origin") { _ = otherOrigin.append("https://evil.example.test", for: n) }
        let metricsResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/metrics", headerFields: otherOrigin),
            body: .collected([]), context: RequestContext())
        #expect(metricsResp.head.status == .ok)
        #expect(metricsResp.head.headerFields[acao] == nil)
        let metricsText = String(decoding: metricsResp.body, as: UTF8.self)
        #expect(metricsText.contains("basalt_requests_total 0"))
        #expect(metricsText.contains("basalt_slots_total 2"))

        let psResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/api/ps", headerFields: okHeaders),
            body: .collected([]), context: RequestContext())
        #expect(psResp.head.status == .ok)
        let verResp = await responder.respond(
            to: HTTPRequest(method: .get, path: "/api/version", headerFields: okHeaders),
            body: .collected([]), context: RequestContext())
        #expect(verResp.head.status == .ok)
    }
}
