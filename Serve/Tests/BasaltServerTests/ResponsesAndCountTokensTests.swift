import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer
import Testing

@testable import BasaltServer

/// OpenAI `/v1/responses` and Anthropic `/v1/messages/count_tokens` wire parsing, turn translation, and end-to-end
/// router execution.
@Suite("OpenAI Responses & Anthropic count_tokens")
struct ResponsesAndCountTokensTests {
    private static func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder().decode(type, from: Data(json.utf8))
    }

    @Test func `Responses request decodes string input, instructions, flat tools, tool_choice, schema and reasoning`()
        throws
    {
        let json = """
            {"input":"Hello","instructions":"Be terse.","max_output_tokens":64,"temperature":0.2,\
            "tools":[{"type":"function","name":"lookup","description":"Find","parameters":{"type":"object"}}],\
            "tool_choice":{"type":"function","name":"lookup"},\
            "text":{"format":{"type":"json_schema","schema":{"type":"object"}}},\
            "reasoning":{"effort":"low"}}
            """
        let req = try Self.decode(OpenAIResponsesRequest.self, json)
        let controls = BasaltHTTPRouter.makeResponsesControls(req)
        #expect(controls.maxTokens == 64 && controls.temperature == 0.2)
        #expect(controls.tools.map(\.function.name) == ["lookup"])
        #expect(controls.toolChoice == .function("lookup"))
        #expect(controls.validateToolChoice() == nil)
        #expect(controls.jsonSchema == #"{"type":"object"}"#)
        let thinking = try #require(req.reasoning?.thinking)
        #expect(thinking.mode == .enabled && thinking.budget == 512)
        let (turns, _) = BasaltHTTPRouter.responsesTurnsAndImages(req)
        #expect(turns.map(\.role) == ["system", "user"])
        #expect(turns[0].content == "Be terse." && turns[1].content == "Hello")
    }

    @Test func `Responses item array maps developer role, function_call and function_call_output with tool name`()
        throws
    {
        let json = """
            {"input":[\
            {"type":"message","role":"developer","content":"Rules"},\
            {"type":"message","role":"user","content":[{"type":"input_text","text":"Find x"}]},\
            {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\\"q\\":\\"x\\"}"},\
            {"type":"function_call_output","call_id":"c1","output":"found"}]}
            """
        let req = try Self.decode(OpenAIResponsesRequest.self, json)
        let (turns, _) = BasaltHTTPRouter.responsesTurnsAndImages(req)
        #expect(turns.map(\.role) == ["system", "user", "assistant", "tool"])
        #expect(turns[2].toolCalls.map(\.function.name) == ["lookup"])
        #expect(turns[3].toolCallID == "c1" && turns[3].name == "lookup" && turns[3].content == "found")
    }

    @Test func `router serves /v1/messages/count_tokens and /v1/responses on a local checkpoint`() async throws {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(modelPath: path, contextCapacity: 256, slotCount: 1)
        let router = BasaltHTTPRouter.makeRouter(
            session: session, mcpServer: BasaltMCPServerFactory.makeServer(session: session))

        func post(_ target: String, _ json: String) async throws -> (HTTPStatus, Data) {
            let req = HTTPRequest(method: .post, path: target)
            let resp = await router.respond(
                to: req, body: .collected(Array(json.utf8)), context: RequestContext())
            let bytes = if let stream = resp.stream { await stream.collect() ?? [] } else { resp.body }
            return (resp.head.status, Data(bytes))
        }

        // 1. /v1/messages/count_tokens (no max_tokens required)
        let (cStatus, cData) = try await post(
            "/v1/messages/count_tokens",
            #"{"system":"Be terse.","messages":[{"role":"user","content":"Hello world"}]}"#)
        #expect(cStatus == .ok)
        let counted = try JSONDecoder().decode(CountOut.self, from: cData)
        #expect(counted.input_tokens > 0)

        // 2. /v1/responses non-streaming
        let (rStatus, rData) = try await post(
            "/v1/responses",
            #"{"input":"Say hi.","max_output_tokens":8,"temperature":0}"#)
        #expect(rStatus == .ok)
        let respObj = try JSONDecoder().decode(RespOut.self, from: rData)
        #expect(respObj.object == "response" && !respObj.output_text.isEmpty)
        #expect(respObj.usage.input_tokens > 0 && respObj.usage.output_tokens > 0)

        // 3. /v1/responses streaming SSE
        let (sStatus, sData) = try await post(
            "/v1/responses",
            #"{"input":"Say hi.","max_output_tokens":8,"temperature":0,"stream":true}"#)
        #expect(sStatus == .ok)
        let sseText = String(decoding: sData, as: UTF8.self)
        #expect(sseText.contains("event: response.created"))
        #expect(sseText.contains("event: response.output_text.delta"))
        #expect(sseText.contains("event: response.completed"))
    }
}

private struct CountOut: Decodable { let input_tokens: Int }
private struct RespOut: Decodable {
    struct Usage: Decodable {
        let input_tokens: Int
        let output_tokens: Int
    }
    let object: String
    let output_text: String
    let usage: Usage
}
