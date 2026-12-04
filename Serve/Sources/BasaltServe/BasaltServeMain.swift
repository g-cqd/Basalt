import AemiHTTP
import AemiMCP
import BasaltServer
import Foundation
import HTTPServer
import HTTPTransport

/// `BasaltServe` — thin CLI delegating all HTTP/1.1+2+3 transport, middleware, routing, and SSE framing
/// to `AemiHTTP` (`HTTPServer` + `MiddlewareChain` + `Router`) and MCP stdio/HTTP to `AemiMCP`.
///
/// Usage:
///   BasaltServe --model /path/to/model.gguf [--host 127.0.0.1] [--port 8080] [--ctx 2048]
///   BasaltServe --model /path/to/model.gguf --mcp
@main
enum BasaltServeCLI {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let modelPath = argument("--model", in: args) else {
            try? FileHandle.standardError.write(
                contentsOf: Data(
                    "Usage: BasaltServe --model <path.gguf> [--host 127.0.0.1] [--port 8080] [--ctx 2048] [--mcp]\n"
                        .utf8))
            exit(2)
        }
        let host = argument("--host", in: args) ?? "127.0.0.1"
        let port = UInt16(argument("--port", in: args) ?? "8080") ?? 8080
        let ctx = Int(argument("--ctx", in: args) ?? "2048") ?? 2048
        let stdioMCP = args.contains("--mcp")

        let session = try await BasaltEngineSession(modelPath: modelPath, contextCapacity: ctx)
        let mcpServer = BasaltMCPServerFactory.makeServer(session: session)

        if stdioMCP {
            await MCPStdioServer.serve(mcpServer)
            return
        }

        let responder = BasaltHTTPRouter.makeResponder(session: session, mcpServer: mcpServer)
        let config = TransportConfiguration(host: host, port: port, backbone: .recommended)
        let server = HTTPServer(
            transport: try TransportFactory.make(config),
            responder: responder,
            handlerExecution: .concurrent,
            clock: ContinuousClock())
        try? FileHandle.standardError.write(
            contentsOf: Data(
                "BasaltServe listening on http://\(host):\(port) (model=\(session.modelName), backends=\(session.backendSummary))\n"
                    .utf8))
        try await server.run()
    }

    private static func argument(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }
}
