import AemiJSON
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

/// `POST /infill`: llama.cpp-compatible code fill-in-the-middle endpoint (`input_prefix` + `input_suffix`).
public struct InfillRequest: Decodable, Sendable {
    public let model: String?
    public let input_prefix: String
    public let input_suffix: String
    public let n_predict: Int?
    public let max_tokens: Int?
    public let temperature: Float?
    public let top_p: Float?
    public let top_k: Int?
    public let min_p: Float?
    public let typical_p: Float?
    public let repeat_penalty: Float?
    public let presence_penalty: Float?
    public let frequency_penalty: Float?
    public let seed: UInt64?
    public let stop: StopParameter?
    public let spm_infill: Bool?
    public let stream: Bool?
}

public struct InfillResponse: Encodable, Sendable {
    public let content: String
    public let model: String
    public let stop: Bool
    public let tokens_evaluated: Int
    public let tokens_predicted: Int
    public let tokens_cached: Int
}

extension BasaltHTTPRouter {
    static func handleInfill(
        request: HTTPRequest, body: RequestBody, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let decoded: InfillRequest
        do {
            decoded = try await body.decode(using: AemiJSONBodyDecoder<InfillRequest>(), for: request)
        } catch {
            return .problem(status: .badRequest, detail: "Invalid /infill payload.")
        }
        let resolved: (session: BasaltEngineSession, profile: BasaltModelRegistry.Profile?)
        do {
            let hit = try await registry.session(for: decoded.model)
            resolved = (hit.session, hit.profile)
        } catch {
            return modelNotFoundProblem(for: decoded.model)
        }
        let session = resolved.session
        guard session.supportsFIM else {
            return .problem(
                status: .badRequest,
                detail: "Model '\(session.modelName)' does not advertise fill-in-the-middle (FIM) tokens.")
        }

        let controls = GenerationControls(
            maxTokens: decoded.max_tokens ?? decoded.n_predict,
            temperature: decoded.temperature, topP: decoded.top_p, topK: decoded.top_k,
            minP: decoded.min_p, typicalP: decoded.typical_p,
            presencePenalty: decoded.presence_penalty, frequencyPenalty: decoded.frequency_penalty,
            repetitionPenalty: decoded.repeat_penalty, seed: decoded.seed,
            stop: decoded.stop?.strings ?? [])
        let genReq = makeGenerationRequest(
            .raw(decoded.input_prefix), suffix: decoded.input_suffix, spmInfill: decoded.spm_infill == true,
            controls: controls, thinking: (.disabled, nil), session: session, profile: resolved.profile)
        let modelID = decoded.model ?? session.modelName

        if decoded.stream == true {
            return stampingSeed(
                genReq.seed,
                on: .serverSentEvents { writer in
                    let keepAlive = startSSEKeepAlive(writer: writer)
                    defer { keepAlive.cancel() }
                    let encoder = AemiJSONBodyEncoder<InfillResponse>()
                    for try await event in session.streamGenerate(genReq) {
                        keepAlive.cancel()
                        if !event.piece.isEmpty || event.isDone {
                            let chunk = InfillResponse(
                                content: event.piece, model: modelID, stop: event.isDone,
                                tokens_evaluated: event.promptTokens,
                                tokens_predicted: event.completionTokens,
                                tokens_cached: event.cachedPromptTokens)
                            if let payload = try? encoder.encode(chunk) {
                                try? await writer.write(sseFrame(payload))
                            }
                        }
                    }
                })
        }

        do {
            let result = try await session.generate(genReq)
            return stampingSeed(
                result.seed,
                on: encodeJSON(
                    InfillResponse(
                        content: result.text, model: modelID, stop: true,
                        tokens_evaluated: result.promptTokens,
                        tokens_predicted: result.completionTokens,
                        tokens_cached: result.cachedPromptTokens)))
        } catch {
            return inferenceProblem(for: error)
        }
    }
}
