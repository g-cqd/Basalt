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
    @Test func `ResponsesStore evicts LRU entries at capacity and handles lookup and delete`() {
        let store = ResponsesStore(capacity: 2)
        func stub(_ id: String) -> OpenAIResponsesResponse {
            OpenAIResponsesResponse(
                id: id, object: "response", created_at: 0, status: "completed", model: "m",
                output: [], output_text: id,
                usage: .init(
                    input_tokens: 1, input_tokens_details: .init(cached_tokens: 0),
                    output_tokens: 1, output_tokens_details: .init(reasoning_tokens: 0), total_tokens: 2))
        }
        store.save(id: "r1", response: stub("r1"), turns: [])
        store.save(id: "r2", response: stub("r2"), turns: [])
        _ = store.lookup("r1")  // touch r1 so r2 becomes LRU
        store.save(id: "r3", response: stub("r3"), turns: [])
        #expect(store.count == 2)
        #expect(store.lookup("r1") != nil && store.lookup("r3") != nil && store.lookup("r2") == nil)
        #expect(store.delete("r1") && !store.delete("r1"))
    }

    @Test func `previous_response_id continues multi-turn state, GET and DELETE manage it, store false skips it`()
        async throws
    {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(modelPath: path, contextCapacity: 256, slotCount: 1)
        let router = BasaltHTTPRouter.makeRouter(
            session: session, mcpServer: BasaltMCPServerFactory.makeServer(session: session))

        func send(_ method: HTTPMethod, _ target: String, _ json: String = "") async throws -> (HTTPStatus, Data) {
            let resp = await router.respond(
                to: HTTPRequest(method: method, path: target),
                body: .collected(Array(json.utf8)), context: RequestContext())
            let bytes = if let stream = resp.stream { await stream.collect() ?? [] } else { resp.body }
            return (resp.head.status, Data(bytes))
        }

        // Turn 1 persisted
        let (s1, d1) = try await send(
            .post, "/v1/responses",
            #"{"input":"Remember the word banana.","max_output_tokens":8,"temperature":0}"#)
        #expect(s1 == .ok)
        let r1 = try JSONDecoder().decode(RespOut.self, from: d1)
        #expect(r1.id.hasPrefix("resp_"))

        // GET retrieves it
        let (sg, dg) = try await send(.get, "/v1/responses/\(r1.id)")
        #expect(sg == .ok)
        #expect(try JSONDecoder().decode(RespOut.self, from: dg).id == r1.id)

        // Turn 2 continues with previous_response_id and has strictly more input tokens than Turn 1
        let (s2, d2) = try await send(
            .post, "/v1/responses",
            #"{"previous_response_id":""# + r1.id + #"","input":"Repeat it.","max_output_tokens":8,"temperature":0}"#)
        #expect(s2 == .ok)
        let r2 = try JSONDecoder().decode(RespOut.self, from: d2)
        #expect(r2.usage.input_tokens > r1.usage.input_tokens)

        // DELETE removes Turn 1 -> subsequent previous_response_id returns 404
        let (sd, _) = try await send(.delete, "/v1/responses/\(r1.id)")
        #expect(sd == .ok)
        let (s404, _) = try await send(
            .post, "/v1/responses",
            #"{"previous_response_id":""# + r1.id + #"","input":"Hi","max_output_tokens":4}"#)
        #expect(s404 == .notFound)

        // store: false does not persist
        let (sNo, dNo) = try await send(
            .post, "/v1/responses",
            #"{"input":"Hi","max_output_tokens":4,"temperature":0,"store":false}"#)
        #expect(sNo == .ok)
        let rNo = try JSONDecoder().decode(RespOut.self, from: dNo)
        let (sMiss, _) = try await send(.get, "/v1/responses/\(rNo.id)")
        #expect(sMiss == .notFound)
    }

    @Test func `streaming /v1/responses emits function_call_arguments.delta on a tool call`() async throws {
        let path = "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let session = try await BasaltEngineSession(modelPath: path, contextCapacity: 512, slotCount: 1)
        let router = BasaltHTTPRouter.makeRouter(
            session: session, mcpServer: BasaltMCPServerFactory.makeServer(session: session))
        let body = """
            {"input":"What is the weather in Lyon? Call get_weather.","max_output_tokens":80,"temperature":0,            "reasoning":{"effort":"none"},"stream":true,            "tools":[{"type":"function","name":"get_weather","description":"Get weather",            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}
            """
        let resp = await router.respond(
            to: HTTPRequest(method: .post, path: "/v1/responses"),
            body: .collected(Array(body.utf8)), context: RequestContext())
        #expect(resp.head.status == .ok)
        let raw = if let stream = resp.stream { await stream.collect() ?? [] } else { resp.body }
        let sse = String(decoding: raw, as: UTF8.self)
        #expect(sse.contains("event: response.created"))
        #expect(sse.contains("event: response.output_item.added"))
        #expect(sse.contains("event: response.function_call_arguments.delta"))
        #expect(sse.contains("event: response.function_call_arguments.done"))
        #expect(sse.contains("event: response.output_item.done"))
        #expect(sse.contains("event: response.completed"))
    }
}

private struct CountOut: Decodable { let input_tokens: Int }
private struct RespOut: Decodable {
    struct Usage: Decodable {
        let input_tokens: Int
        let output_tokens: Int
    }
    let id: String
    let object: String
    let output_text: String
    let usage: Usage
}
