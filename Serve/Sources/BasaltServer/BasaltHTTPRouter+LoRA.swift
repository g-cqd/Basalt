import AemiJSON
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

/// llama.cpp-compatible runtime LoRA adapter endpoints: `GET /lora-adapters` and `POST /lora-adapters`.
extension BasaltHTTPRouter {
    public struct LoRAScaleUpdate: Decodable, Sendable {
        public let id: Int
        public let scale: Float
    }

    static func handleListLoRAAdapters(session: BasaltEngineSession) async -> ServerResponse {
        encodeJSON(await session.listLoRAAdapters())
    }

    static func handleSetLoRAAdapters(
        request: HTTPRequest, body: RequestBody, session: BasaltEngineSession
    ) async -> ServerResponse {
        let updates: [LoRAScaleUpdate]
        do {
            updates = try await body.decode(
                using: AemiJSONBodyDecoder<[LoRAScaleUpdate]>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /lora-adapters payload; expected [{id, scale}].")
        }
        do {
            let updated = try await session.setLoRAScales(updates.map { ($0.id, $0.scale) })
            return encodeJSON(updated)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid LoRA adapter update: \(error)")
        }
    }
}
