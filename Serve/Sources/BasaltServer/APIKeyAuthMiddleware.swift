import Foundation
public import HTTPCore
public import HTTPServer

/// Constant-time API key authentication middleware accepting `Authorization: Bearer <key>` or `x-api-key: <key>`.
/// `GET /health` and CORS `OPTIONS` preflights bypass authentication so health probes and browsers still negotiate.
public struct APIKeyAuthMiddleware: SyncGateMiddleware {
    private let expected: [UInt8]

    public init(apiKey: String) {
        self.expected = Array(apiKey.utf8)
    }

    public func shortCircuitResponse(
        for request: HTTPRequest, context: RequestContext
    ) -> ServerResponse? {
        if request.method == .options || (request.method == .get && request.path == "/health") {
            return nil
        }
        guard let candidate = Self.extractToken(from: request.headerFields),
            Self.constantTimeEqual(candidate, expected)
        else {
            var response = ServerResponse.problem(
                status: .unauthorized, detail: "Missing or invalid API key.")
            _ = response.head.headerFields.append("Bearer", for: .wwwAuthenticate)
            return response
        }
        return nil
    }

    public func decorateResponse(
        _ response: inout ServerResponse, request: HTTPRequest, context: RequestContext
    ) {}

    private static func extractToken(from headers: HTTPFields) -> [UInt8]? {
        if let auth = headers[.authorization] {
            let trimmed = auth.trimmingCharacters(in: .whitespaces)
            if trimmed.count > 7, trimmed.prefix(7).lowercased() == "bearer " {
                return Array(trimmed.dropFirst(7).trimmingCharacters(in: .whitespaces).utf8)
            }
        }
        if let name = HTTPFieldName("x-api-key"), let key = headers[name] {
            return Array(key.trimmingCharacters(in: .whitespaces).utf8)
        }
        return nil
    }

    /// Constant-time byte comparison that folds length inequality into the XOR accumulator without early exit.
    static func constantTimeEqual(_ a: [UInt8], _ b: [UInt8]) -> Bool {
        guard !b.isEmpty else { return false }
        var diff: UInt8 = a.count == b.count ? 0 : 1
        let maxLen = Swift.max(a.count, b.count)
        for i in 0 ..< maxLen {
            let lhs: UInt8 = i < a.count ? a[i] : 0
            let rhs: UInt8 = i < b.count ? b[i] : 0
            diff |= lhs ^ rhs
        }
        return diff == 0
    }
}
