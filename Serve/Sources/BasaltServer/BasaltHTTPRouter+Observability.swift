import AemiJSON
import BasaltEngine
import Foundation
import HTTPCore
import HTTPServer

#if canImport(Darwin)
    import Darwin
#endif

/// Observability & Ollama operational endpoints: Prometheus `GET /metrics`, `GET /slots`, `GET /api/ps`,
/// and `GET /api/version`.
extension BasaltHTTPRouter {
    private struct OllamaRunningModel: Encodable, Sendable {
        let name: String
        let model: String
        let size: Int64
        let size_vram: Int64
    }

    private struct OllamaPSResponse: Encodable, Sendable {
        let models: [OllamaRunningModel]
    }

    private struct OllamaVersionResponse: Encodable, Sendable {
        let version: String
    }

    static func handleMetrics(session: BasaltEngineSession) async -> ServerResponse {
        let snap = await session.telemetry()
        let memoryLevelPercent = Self.memoryStatusPercent()
        let body = """
            # HELP basalt_requests_total Total completed generation requests.
            # TYPE basalt_requests_total counter
            basalt_requests_total \(snap.requestsTotal)
            # HELP basalt_prompt_tokens_total Total prompt tokens evaluated.
            # TYPE basalt_prompt_tokens_total counter
            basalt_prompt_tokens_total \(snap.promptTokensTotal)
            # HELP basalt_cached_prefix_tokens_total Total prompt tokens served from prefix cache.
            # TYPE basalt_cached_prefix_tokens_total counter
            basalt_cached_prefix_tokens_total \(snap.cachedPromptTokensTotal)
            # HELP basalt_completion_tokens_total Total generated completion tokens.
            # TYPE basalt_completion_tokens_total counter
            basalt_completion_tokens_total \(snap.completionTokensTotal)
            # HELP basalt_generation_seconds_total Cumulative generation wall seconds.
            # TYPE basalt_generation_seconds_total counter
            basalt_generation_seconds_total \(snap.generationSecondsTotal)
            # HELP basalt_batched_waves_total Total weight-sharing multi-sequence decode waves.
            # TYPE basalt_batched_waves_total counter
            basalt_batched_waves_total \(snap.batchedWavesTotal)
            # HELP basalt_memory_pressure_events_total macOS memory-pressure events handled by KV flexing.
            # TYPE basalt_memory_pressure_events_total counter
            basalt_memory_pressure_events_total \(snap.memoryPressureEventsTotal)
            # HELP basalt_slots_total Total configured KV slots.
            # TYPE basalt_slots_total gauge
            basalt_slots_total \(snap.slotCount)
            # HELP basalt_slots_active Currently occupied KV slots.
            # TYPE basalt_slots_active gauge
            basalt_slots_active \(snap.activeSlots)
            # HELP basalt_context_capacity Configured context token capacity per slot.
            # TYPE basalt_context_capacity gauge
            basalt_context_capacity \(snap.contextCapacity)
            # HELP basalt_memory_status_percent macOS kern.memorystatus_level remaining free-memory percentage (0-100).
            # TYPE basalt_memory_status_percent gauge
            basalt_memory_status_percent \(memoryLevelPercent)
            """
        var response = ServerResponse.text(body)
        _ = response.head.headerFields.setValue("text/plain; version=0.0.4; charset=utf-8", for: .contentType)
        return response
    }

    private static func memoryStatusPercent() -> Int {
        #if canImport(Darwin)
            var level: Int32 = 0
            var size = MemoryLayout<Int32>.size
            let status = unsafe sysctlbyname("kern.memorystatus_level", &level, &size, nil, 0)
            return status == 0 ? Int(level) : -1
        #else
            return -1
        #endif
    }

    static func handleSlots(session: BasaltEngineSession) async -> ServerResponse {
        let snap = await session.telemetry()
        return encodeJSON(snap.slots)
    }

    static func handleOllamaPS(
        session: BasaltEngineSession, registry: BasaltModelRegistry
    ) async -> ServerResponse {
        let loaded = await registry.listModels().filter(\.isLoaded)
        let models: [OllamaRunningModel] =
            loaded.isEmpty
            ? [OllamaRunningModel(name: session.modelName, model: session.modelName, size: 0, size_vram: 0)]
            : loaded.map { entry in
                OllamaRunningModel(
                    name: entry.id, model: entry.id, size: entry.byteSize, size_vram: entry.byteSize)
            }
        return encodeJSON(OllamaPSResponse(models: models))
    }

    static func handleOllamaVersion() -> ServerResponse {
        encodeJSON(OllamaVersionResponse(version: "0.1.0"))
    }
}
