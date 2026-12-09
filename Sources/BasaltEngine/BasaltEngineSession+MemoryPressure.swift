import BasaltCore
import Foundation

#if canImport(Darwin)
    import Dispatch
#endif

/// Event-driven macOS memory-pressure listener (`DispatchSource.makeMemoryPressureSource`, 0 idle wakeups) that
/// trims idle KV slots and warm prefix buffers on `.warning` / `.critical` without interrupting active generations.
final class MemoryPressureMonitor: Sendable {
    #if canImport(Darwin)
        // DispatchSourceMemoryPressure is thread-safe once started and cancelled once in deinit.
        private let source: any DispatchSourceMemoryPressure

        init(onPressure: @escaping @Sendable (_ critical: Bool) -> Void) {
            let src = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical],
                queue: DispatchQueue.global(qos: .utility))
            src.setEventHandler {
                let critical = src.data.contains(.critical)
                onPressure(critical)
            }
            src.resume()
            self.source = src
        }

        deinit {
            source.cancel()
        }
    #else
        init(onPressure: @escaping @Sendable (_ critical: Bool) -> Void) { _ = onPressure }
    #endif
}

extension BasaltEngineSession {
    /// Builds an `F_NOCACHE` `TieredExpertBank` automatically when a sparse MoE checkpoint exceeds safe physical RAM.
    static func autoExpertBank(for weights: ModelWeights, fileSizeBytes: Int) -> TieredExpertBank? {
        guard weights.architecture.sparsity != nil else { return nil }
        let physical = Int(ProcessInfo.processInfo.physicalMemory)
        let safeBudget = Swift.max(0, physical - Swift.max(physical / 4, 3 << 30))
        guard fileSizeBytes > safeBudget else { return nil }
        let bankBudget = Swift.max(256 << 20, safeBudget / 2)
        return try? TieredExpertBank.build(for: weights, budgetBytes: bankBudget)
    }

    func installMemoryPressureMonitor() {
        memoryPressureMonitor = MemoryPressureMonitor { [weak self] critical in
            guard let self else { return }
            Task { await self.handleMemoryPressure(critical: critical) }
        }
    }

    /// Trims idle KV cache slots in response to macOS memory pressure without disturbing any active request.
    /// - Parameter critical: On `.warning` (`false`), keeps at most one most-recently-used idle slot warm; on
    ///   `.critical` (`true`), drops every idle slot and releases its GPU KV/recurrent buffers immediately.
    /// - Returns: Number of idle slots evicted and freed.
    @discardableResult
    public func handleMemoryPressure(critical: Bool) -> Int {
        recordMemoryPressureEvent()
        if let bank = model.expertBank {
            let current = bank.stats().budgetBytes
            _ = bank.trim(toBudgetBytes: critical ? 0 : current / 2)
        }
        let idleIndices = slots.indices
            .filter { !slots[$0].inUse }
            .sorted { slots[$0].lastUsed < slots[$1].lastUsed }
        let keepIdle = critical ? 0 : 1
        let dropCount = Swift.max(0, idleIndices.count - keepIdle)
        guard dropCount > 0 else { return 0 }
        let toDrop = Set(idleIndices.prefix(dropCount))
        var kept: [PrefixCacheSlot] = []
        kept.reserveCapacity(slots.count - dropCount)
        for (index, slot) in slots.enumerated() {
            if toDrop.contains(index) {
                slot.cache.reset()
            } else {
                kept.append(slot)
            }
        }
        slots = kept
        return dropCount
    }
}
