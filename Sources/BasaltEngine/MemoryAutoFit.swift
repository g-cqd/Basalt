public import Foundation

/// Pure, deterministic context-capacity and slot-count auto-sizer (`--fit`) built directly on `ModelInfo.estimatedMemory`
/// so weights, KV caches and runtime overhead stay inside a safe share of physical RAM.
public enum MemoryAutoFit {
    public struct Recommendation: Sendable, Equatable {
        public let contextCapacity: Int
        public let slotCount: Int
        public let estimatedKVBytesPerSlot: Int
        public let safeBudgetBytes: Int

        /// Recommended per-slot `cacheBudgetBytes` to pass to `BasaltEngineSession` so the engine
        /// never rejects the auto-fitted context with `cacheBudgetExceeded`.
        public var recommendedCacheBudgetBytes: Int {
            Swift.max(estimatedKVBytesPerSlot, 256 << 20)
        }
    }

    private static let contextLadder = [2048, 4096, 8192, 16384, 32768]

    /// Effective resident bytes for auto-fit: sparse MoE models exceeding `safeBudget` run via
    /// `TieredExpertBank` (`safeBudget / 2` hot LRU bank + dense non-expert overhead) rather than pinning
    /// all cold experts in RAM.
    private static func residentBytes(
        for info: ModelInfo,
        estimate: ModelInfo.MemoryEstimate,
        safeBudget: Int
    ) -> Int64 {
        if info.isSparseMoE, estimate.weightBytes > Int64(safeBudget) {
            let bankBudget = Int64(Swift.max(256 << 20, safeBudget / 2))
            let denseShare = Swift.min(estimate.weightBytes / 5, Int64(safeBudget / 4))
            return bankBudget + denseShare + estimate.kvCacheBytesTotal + estimate.overheadBytes
        }
        return estimate.totalBytes
    }

    /// Recommends `(contextCapacity, slotCount)` for `info` given `physicalMemoryBytes`, honoring explicit pins.
    public static func recommend(
        info: ModelInfo,
        physicalMemoryBytes: Int,
        kvPrecision: KVCachePrecision = .float16,
        requestedCtx: Int? = nil,
        requestedSlots: Int? = nil
    ) -> Recommendation {
        // Reserve at least 25% of physical RAM or 3 GiB (whichever is larger) for macOS and Metal scratch.
        let osReserve = Swift.max(physicalMemoryBytes / 4, 3 << 30)
        let safeBudget = Swift.max(0, physicalMemoryBytes - osReserve)
        let maxModelCtx = Swift.max(2048, info.contextLength)

        if let fixedCtx = requestedCtx, let fixedSlots = requestedSlots {
            let est = info.estimatedMemory(
                contextCapacity: Swift.max(256, fixedCtx), kvCachePrecision: kvPrecision,
                slotCount: Swift.max(1, fixedSlots))
            return Recommendation(
                contextCapacity: Swift.max(256, fixedCtx), slotCount: Swift.max(1, fixedSlots),
                estimatedKVBytesPerSlot: Int(est.kvCacheBytesPerSlot), safeBudgetBytes: safeBudget)
        }

        let targetSlots =
            requestedSlots ?? (physicalMemoryBytes >= (32 << 30) ? 4 : (physicalMemoryBytes >= (24 << 30) ? 2 : 1))

        if let fixedCtx = requestedCtx {
            let ctx = Swift.max(256, fixedCtx)
            var chosenSlots = requestedSlots ?? 1
            if requestedSlots == nil {
                for slots in [4, 3, 2, 1] {
                    let est = info.estimatedMemory(
                        contextCapacity: ctx, kvCachePrecision: kvPrecision, slotCount: slots)
                    if Self.residentBytes(for: info, estimate: est, safeBudget: safeBudget) <= Int64(safeBudget) {
                        chosenSlots = slots
                        break
                    }
                }
            }
            let est = info.estimatedMemory(contextCapacity: ctx, kvCachePrecision: kvPrecision, slotCount: chosenSlots)
            return Recommendation(
                contextCapacity: ctx, slotCount: chosenSlots,
                estimatedKVBytesPerSlot: Int(est.kvCacheBytesPerSlot), safeBudgetBytes: safeBudget)
        }

        let candidates = contextLadder.filter { $0 <= maxModelCtx }
        let ladder = candidates.isEmpty ? [maxModelCtx] : candidates
        var bestCtx = ladder[0]
        var bestSlots = requestedSlots ?? 1
        for ctx in ladder.reversed() {
            let slotsToTry = requestedSlots.map { [$0] } ?? [targetSlots, 2, 1]
            if let fitSlots = slotsToTry.first(where: { slots in
                guard slots >= 1 else { return false }
                let est = info.estimatedMemory(contextCapacity: ctx, kvCachePrecision: kvPrecision, slotCount: slots)
                return Self.residentBytes(for: info, estimate: est, safeBudget: safeBudget) <= Int64(safeBudget)
            }) {
                bestCtx = ctx
                bestSlots = fitSlots
                break
            }
        }
        let est = info.estimatedMemory(contextCapacity: bestCtx, kvCachePrecision: kvPrecision, slotCount: bestSlots)
        return Recommendation(
            contextCapacity: bestCtx, slotCount: Swift.max(1, bestSlots),
            estimatedKVBytesPerSlot: Int(est.kvCacheBytesPerSlot), safeBudgetBytes: safeBudget)
    }

    /// Reads model header from `modelURL` and sizes for the current Mac's physical RAM.
    public static func hostRecommend(
        modelURL: URL,
        kvPrecision: KVCachePrecision = .float16,
        requestedCtx: Int? = nil,
        requestedSlots: Int? = nil
    ) throws -> Recommendation {
        let info = try ModelInfo.read(url: modelURL)
        return recommend(
            info: info,
            physicalMemoryBytes: Int(ProcessInfo.processInfo.physicalMemory),
            kvPrecision: kvPrecision,
            requestedCtx: requestedCtx,
            requestedSlots: requestedSlots)
    }
}
