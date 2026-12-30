import AemiKernel
import Foundation

/// Flash-MoE non-blocking background `L+1` expert prefetcher over `TieredExpertBank`:
/// overlaps `F_NOCACHE` `pread` streaming for upcoming layer `L+1` experts with current-layer GPU compute,
/// respecting `budgetBytes`, skipping already-resident entries, and deduplicating in-flight reads.
extension TieredExpertBank {
    /// Snapshot of asynchronous `L+1` prefetch telemetry.
    public struct PrefetchStats: Sendable, Equatable {
        public let prefetchedCount: Int
        public let deduplicatedCount: Int
        public let inFlightCount: Int
    }

    struct PrefetchState: Sendable {
        var inFlight: Set<ExpertKey> = []
        var pendingIDs: Set<UInt64> = []
        var activeTasks: [UInt64: Task<Void, Never>] = [:]
        var nextTaskID: UInt64 = 1
        var prefetchedCount = 0
        var deduplicatedCount = 0
    }

    /// Launches non-blocking background `F_NOCACHE` `pread` warming for `experts` in `layer`
    /// (typically `layer = currentLayer + 1`), returning immediately without stalling the caller.
    /// Skips experts that are already resident, already in flight, missing, or larger than `budgetBytes`.
    public func prefetchExperts(layer: Int, experts: [Int]) {
        let budget = currentBudgetBytes()
        guard budget > 0, !experts.isEmpty else { return }
        var toLaunch: [(ExpertKey, ExpertLocation)] = []
        toLaunch.reserveCapacity(experts.count)

        for index in experts {
            let key = ExpertKey(layer: layer, expert: index)
            guard let location = locations[key], location.totalBytes <= budget else { continue }
            if isResident(key) {
                prefetchState.withLock { $0.deduplicatedCount += 1 }
                continue
            }
            let admitted = prefetchState.withLock { ps -> Bool in
                if ps.inFlight.contains(key) {
                    ps.deduplicatedCount += 1
                    return false
                }
                ps.inFlight.insert(key)
                return true
            }
            if admitted {
                toLaunch.append((key, location))
            }
        }

        guard !toLaunch.isEmpty else { return }
        for (key, location) in toLaunch {
            let taskID = prefetchState.withLock { ps -> UInt64 in
                let id = ps.nextTaskID
                ps.nextTaskID &+= 1
                ps.pendingIDs.insert(id)
                return id
            }
            let task = Task.detached(priority: .utility) { [self] in
                defer {
                    self.prefetchState.withLock { ps in
                        ps.inFlight.remove(key)
                        ps.pendingIDs.remove(taskID)
                        ps.activeTasks.removeValue(forKey: taskID)
                    }
                }
                guard !self.isResident(key) else {
                    self.prefetchState.withLock { $0.deduplicatedCount += 1 }
                    return
                }
                guard let weights = try? self.readExpertFromDisk(location) else { return }
                self.insertPrefetched(weights, for: key, bytes: location.totalBytes)
                self.prefetchState.withLock { $0.prefetchedCount += 1 }
            }
            prefetchState.withLock { ps in
                // Monotonic `taskID` is removed only by this task's own `defer`, preventing any stale leak.
                if ps.pendingIDs.contains(taskID) {
                    ps.activeTasks[taskID] = task
                }
            }
        }
    }

    /// Awaits completion of all currently scheduled background prefetch tasks (deterministic test & shutdown barrier).
    public func waitForPrefetch() async {
        while true {
            let pending = prefetchState.withLock { Array($0.activeTasks.values) }
            guard !pending.isEmpty else { return }
            for task in pending {
                await task.value
            }
        }
    }

    /// Returns cumulative asynchronous prefetch telemetry (`prefetchedCount`, `deduplicatedCount`, `inFlightCount`).
    public func prefetchStats() -> PrefetchStats {
        prefetchState.withLock { ps in
            PrefetchStats(
                prefetchedCount: ps.prefetchedCount,
                deduplicatedCount: ps.deduplicatedCount,
                inFlightCount: ps.inFlight.count)
        }
    }
}
