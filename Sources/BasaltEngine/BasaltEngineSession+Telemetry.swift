import BasaltCore
import Foundation
import Synchronization

/// Live serving counters and per-slot residency snapshots for `GET /metrics` and `GET /slots`.
extension BasaltEngineSession {
    public struct SlotSnapshot: Sendable, Equatable, Codable {
        public let id: Int
        public let in_use: Bool
        public let cached_tokens: Int
        public let capacity: Int
        public let has_prefix_checkpoint: Bool
    }

    public struct TelemetrySnapshot: Sendable, Equatable {
        public let requestsTotal: Int
        public let promptTokensTotal: Int
        public let cachedPromptTokensTotal: Int
        public let completionTokensTotal: Int
        public let generationSecondsTotal: Double
        public let batchedWavesTotal: Int
        public let memoryPressureEventsTotal: Int
        public let slotCount: Int
        public let activeSlots: Int
        public let contextCapacity: Int
        public let slots: [SlotSnapshot]
    }

    struct TelemetryCounters: Sendable {
        var requests = 0
        var promptTokens = 0
        var cachedPromptTokens = 0
        var completionTokens = 0
        var generationSeconds = 0.0
        var batchedWaves = 0
        var memoryPressureEvents = 0
    }

    func recordMemoryPressureEvent() {
        telemetryCounters.withLock { $0.memoryPressureEvents += 1 }
    }

    func recordBatchedWave() {
        telemetryCounters.withLock { $0.batchedWaves += 1 }
    }

    func recordTelemetry(
        promptTokens: Int, cachedPromptTokens: Int, completionTokens: Int, durationSeconds: Double
    ) {
        telemetryCounters.withLock { c in
            c.requests += 1
            c.promptTokens += promptTokens
            c.cachedPromptTokens += cachedPromptTokens
            c.completionTokens += completionTokens
            c.generationSeconds += Swift.max(0, durationSeconds)
        }
    }

    /// Returns a point-in-time snapshot of cumulative counters and every KV slot's state.
    public func telemetry() -> TelemetrySnapshot {
        let counters = telemetryCounters.withLock { $0 }
        let slotSnapshots: [SlotSnapshot] = slots.enumerated()
            .map { index, slot in
                let hasCheckpoint = (slot.cache as? any RecurrentStateRewinding)?.prefixCheckpointPosition != nil
                return SlotSnapshot(
                    id: index, in_use: slot.inUse, cached_tokens: slot.tokens.count,
                    capacity: contextCapacity, has_prefix_checkpoint: hasCheckpoint)
            }
        return TelemetrySnapshot(
            requestsTotal: counters.requests,
            promptTokensTotal: counters.promptTokens,
            cachedPromptTokensTotal: counters.cachedPromptTokens,
            completionTokensTotal: counters.completionTokens,
            generationSecondsTotal: counters.generationSeconds,
            batchedWavesTotal: counters.batchedWaves,
            memoryPressureEventsTotal: counters.memoryPressureEvents,
            slotCount: slotCount,
            activeSlots: slotSnapshots.filter(\.in_use).count,
            contextCapacity: contextCapacity,
            slots: slotSnapshots)
    }
}
