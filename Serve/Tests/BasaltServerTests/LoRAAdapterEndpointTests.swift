import BasaltCore
import BasaltEngine
import BasaltFormats
import Foundation
import HTTPCore
import HTTPServer
import Testing

@testable import BasaltServer

/// Runtime hot-swap LoRA endpoints (`GET /lora-adapters`, `POST /lora-adapters`): toggling scale between `0.0` and
/// non-zero cleanly swaps between exact base weights and adapted weights without reloading the base model.
@Suite("Runtime hot-swap LoRA endpoints", .serialized)
struct LoRAAdapterEndpointTests {
    private static func writeLoRAGGUF(
        to url: URL, target: String, inCols: Int, outRows: Int, rank: Int, alpha: Float
    ) throws {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { raw in unsafe out.append(contentsOf: raw) }
        }
        func appendStr(_ s: String) {
            let b = Array(s.utf8)
            appendLE(UInt64(b.count))
            out.append(contentsOf: b)
        }
        let aVals = (0 ..< inCols * rank).map { Float(sin(Double($0) * 0.11)) * 0.25 }
        let bVals = (0 ..< rank * outRows).map { Float(cos(Double($0) * 0.17)) * 0.25 }
        let tensors: [(String, [Int], [Float])] = [
            ("\(target).lora_a", [inCols, rank], aVals),
            ("\(target).lora_b", [rank, outRows], bVals)
        ]
        out.append(contentsOf: [0x47, 0x47, 0x55, 0x46])
        appendLE(UInt32(3))
        appendLE(UInt64(tensors.count))
        appendLE(UInt64(1))
        appendStr("adapter.lora.alpha")
        appendLE(UInt32(6))
        appendLE(alpha.bitPattern)
        var offset = 0
        for (name, dims, vals) in tensors {
            appendStr(name)
            appendLE(UInt32(dims.count))
            for d in dims { appendLE(UInt64(d)) }
            appendLE(UInt32(0))
            appendLE(UInt64(offset))
            offset = (offset + vals.count * 4 + 31) & ~31
        }
        let pad = (32 - (out.count % 32)) % 32
        if pad > 0 { out.append(Data(count: pad)) }
        for (_, _, vals) in tensors {
            let data = vals.withUnsafeBytes { raw in unsafe Data(raw) }
            out.append(data)
            let rem = (32 - (data.count % 32)) % 32
            if rem > 0 { out.append(Data(count: rem)) }
        }
        try out.write(to: url)
    }

    @Test func `GET and POST /lora-adapters hot-swap scales cleanly and reject unknown IDs`() async throws {
        let modelPath = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: modelPath) else { return }
        let baseWeights = try GGUFFormat.load(at: URL(fileURLWithPath: modelPath))
        let target = "blk.0.attn_q.weight"
        let dims = try baseWeights.descriptor(of: target).shape.dimensions

        let loraURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-hotswap-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: loraURL) }
        try Self.writeLoRAGGUF(to: loraURL, target: target, inCols: dims[0], outRows: dims[1], rank: 2, alpha: 8.0)

        let baselineSession = try await BasaltEngineSession(modelPath: modelPath, contextCapacity: 256, slotCount: 1)
        let probeReq = ChatGenerationRequest(
            messages: [(role: "user", content: "Say hello.")], maxTokens: 8, temperature: 0)
        let baselineScore = try await baselineSession.score(probeReq, continuation: "Hello!")

        let session = try await BasaltEngineSession(
            modelPath: modelPath, contextCapacity: 256, slotCount: 1,
            loraAdapters: [(url: loraURL, scale: 1.0)])
        let router = BasaltHTTPRouter.makeRouter(
            session: session, mcpServer: BasaltMCPServerFactory.makeServer(session: session))

        // 1. GET lists adapter 0 at scale 1.0
        let listResp = await router.respond(
            to: HTTPRequest(method: .get, path: "/lora-adapters"), body: .collected([]), context: RequestContext())
        #expect(listResp.head.status == .ok)
        let listed = try JSONDecoder().decode([BasaltEngineSession.LoRAAdapterInfo].self, from: Data(listResp.body))
        #expect(listed.count == 1 && listed[0].id == 0 && listed[0].scale == 1.0 && listed[0].adapted_tensors == 1)
        let adaptedScore = try await session.score(probeReq, continuation: "Hello!")
        #expect(abs(adaptedScore.mean - baselineScore.mean) > 1e-4)

        // 2. POST scale 0.0 reverts to exact base model logprobs without reloading the GGUF
        let offResp = await router.respond(
            to: HTTPRequest(method: .post, path: "/lora-adapters"),
            body: .collected(Array(#"[{"id":0,"scale":0.0}]"#.utf8)), context: RequestContext())
        #expect(offResp.head.status == .ok)
        let offScore = try await session.score(probeReq, continuation: "Hello!")
        #expect(abs(offScore.mean - baselineScore.mean) < 1e-4)

        // 3. Unknown adapter ID returns HTTP 400
        let badResp = await router.respond(
            to: HTTPRequest(method: .post, path: "/lora-adapters"),
            body: .collected(Array(#"[{"id":9,"scale":1.0}]"#.utf8)), context: RequestContext())
        #expect(badResp.head.status == .badRequest)
    }
}
