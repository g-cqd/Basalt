import BasaltCore
import BasaltFormats
import Foundation

/// Runtime LoRA adapter registry & hot-swap (`GET`/`POST /lora-adapters`): adjusts adapter scales against the
/// retained file-mapped `baseWeights` without reloading the base model, recompiles Metal decode, and invalidates
/// KV/prefix caches so stale activations from the previous adapter are never reused.
extension BasaltEngineSession {
    public struct LoRAAdapterInfo: Codable, Sendable, Equatable {
        public let id: Int
        public let path: String
        public let scale: Float
        public let adapted_tensors: Int
    }

    struct LoadedLoRA: Sendable {
        let id: Int
        let path: String
        let adapter: GGUFLoRAAdapter
        var scale: Float
    }

    /// Lists all loaded LoRA adapters and their current active scales.
    public func listLoRAAdapters() -> [LoRAAdapterInfo] {
        loraRegistry.map {
            LoRAAdapterInfo(id: $0.id, path: $0.path, scale: $0.scale, adapted_tensors: $0.adapter.pairs.count)
        }
    }

    /// Updates active scales for the given adapter IDs (e.g., `0.0` to disable), rebuilds the merged weight overlay
    /// from `baseWeights`, recompiles Metal decode, and clears KV slots so no pre-swap KV state survives.
    public func setLoRAScales(_ updates: [(id: Int, scale: Float)]) async throws -> [LoRAAdapterInfo] {
        for (id, _) in updates {
            guard loraRegistry.indices.contains(id) else {
                throw EngineError.shapeMismatch(expected: [loraRegistry.count], actual: [id])
            }
        }
        var changed = false
        for (id, scale) in updates where loraRegistry[id].scale != scale {
            loraRegistry[id].scale = scale
            changed = true
        }
        guard changed else { return listLoRAAdapters() }

        var effective = baseWeights
        for entry in loraRegistry where entry.scale != 0 {
            effective = try entry.adapter.apply(to: effective, scale: entry.scale)
        }
        var rebuilt = try LanguageModel(weights: effective, dispatcher: dispatcher)
        if metal != nil {
            let probe = try makeCache()
            let (prepared, _) = await rebuilt.preparingDecode(over: probe)
            rebuilt = prepared
        }
        self.model = rebuilt
        self.preparedPrefillWidths = false
        // Invalidate all KV slots and cached tokens so nothing from the previous adapter leaks.
        for index in slots.indices {
            slots[index].cache.reset()
            slots[index].tokens.removeAll(keepingCapacity: true)
        }
        return listLoRAAdapters()
    }
}
