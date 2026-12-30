// @dl:disable near-clone -- @Proof/@Spec formal contract attribute block shares macro syntax across verified kernels
internal import Contracts

/// Machine-checked formal verification contracts for `Basalt` (`fcheck verify` -> Z3 SMT2 + Lean 4 `BasaltSpec`).
/// Every predicate here models an exact safety, bounds, or state-machine invariant enforced across
/// KV caching, speculative decoding, GGUF/BSKV/OECP loading, ANE/CoreML scheduling, and FastLmHead.
@Proof(.realizes, .tla("ModelRegistryLifecycle!TypeOK"))
@Proof(.realizes, .tla("ModelRegistryLifecycle!AtMostOneInFlightLoadPerModel"))
@Proof(.realizes, .tla("ModelRegistryLifecycle!ZeroLeakedSessions"))
public enum BasaltFormalContracts {
    // MARK: - 1. KV Cache & SWA Ring Safety

    /// Proved per-layer SWA ring capacity: local SWA layers cap at `min(fullCapacity, slidingWindow)` when
    /// `slidingWindow > 0`, global layers retain `fullCapacity`, and result is always in `1 ... fullCapacity`.
    @Proof(.realizes, .smt2("swaLayerCapacity"))
    @Spec(
        requires: [
            "isLocal >= 0", "isLocal <= 1",
            "fullCapacity >= 1", "fullCapacity <= 1048576",
            "slidingWindow >= 0", "slidingWindow <= 1048576"
        ],
        ensures: [
            "result >= 1",
            "result <= fullCapacity",
            "implies(isLocal == 0 || slidingWindow == 0, result == fullCapacity)",
            "implies(isLocal == 1 && slidingWindow > 0 && slidingWindow < fullCapacity, result == slidingWindow)"
        ]
    )
    public static func swaLayerCapacity(isLocal: Int, fullCapacity: Int, slidingWindow: Int) -> Int {
        if isLocal == 0 || slidingWindow <= 0 { return fullCapacity }
        return slidingWindow < fullCapacity ? slidingWindow : fullCapacity
    }

    /// Proved KV truncation safety gate (`SpeculativeKVRollback`): truncating to `targetLen` is admissible iff
    /// `targetLen >= evictedCount` and `targetLen <= residentLen` (never truncates below evicted SWA floor or past resident length).
    @Proof(.realizes, .smt2("canTruncateKV"))
    @Proof(.realizes, .tla("SpeculativeKVRollback!TypeOK"))
    @Proof(.realizes, .tla("SpeculativeKVRollback!NeverTruncatesBelowEvicted"))
    @Spec(
        requires: [
            "targetLen >= 0", "targetLen <= 1048576",
            "evictedCount >= 0", "evictedCount <= 1048576",
            "residentLen >= 0", "residentLen <= 1048576"
        ],
        ensures: [
            "implies(targetLen < evictedCount || targetLen > residentLen, !result)",
            "implies(targetLen >= evictedCount && targetLen <= residentLen, result)"
        ]
    )
    public static func canTruncateKV(targetLen: Int, evictedCount: Int, residentLen: Int) -> Bool {
        targetLen >= evictedCount && targetLen <= residentLen
    }

    /// Proved speculative rollback committed length: after drafting `drafted` tokens from `baseLen` and accepting
    /// `accepted` draft tokens plus 1 bonus token, the new committed length lies strictly in `baseLen + 1 ... baseLen + drafted + 1`.
    @Proof(.realizes, .smt2("speculativeCommittedLen"))
    @Proof(.realizes, .tla("SpeculativeKVRollback!CacheMatchesCommittedLen"))
    @Proof(.realizes, .tla("SpeculativeKVRollback!MonotonicCommitted"))
    @Spec(
        requires: [
            "baseLen >= 0", "baseLen <= 1000000",
            "drafted >= 1", "drafted <= 32",
            "accepted >= 0", "accepted <= drafted"
        ],
        ensures: [
            "result >= baseLen + 1",
            "result <= baseLen + drafted + 1",
            "result == baseLen + accepted + 1"
        ]
    )
    public static func speculativeCommittedLen(baseLen: Int, drafted: Int, accepted: Int) -> Int {
        baseLen + accepted + 1
    }

    /// Proved snapshot buffer-slice bounds check (`MetalKeyValueCache+Snapshot` transactional restore):
    /// a `memcpy` of `count` bytes at `offset` into a `bufferLength`-byte `MTLBuffer` is safe iff all values
    /// are non-negative and `offset + count <= bufferLength`.
    @Proof(.realizes, .smt2("snapshotSliceFits"))
    @Proof(.realizes, .tla("SSDPrefixSnapshotAtomicity!TypeOK"))
    @Proof(.realizes, .tla("SSDPrefixSnapshotAtomicity!NeverPartialCorruptedCache"))
    @Proof(.realizes, .tla("SSDPrefixSnapshotAtomicity!DiskSnapshotAlwaysComplete"))
    @Spec(
        requires: [
            "offset >= -1", "offset <= 1073741824",
            "count >= -1", "count <= 1073741824",
            "bufferLength >= 0", "bufferLength <= 1073741824"
        ],
        ensures: [
            "implies(offset < 0 || count < 0 || offset + count > bufferLength, !result)",
            "implies(offset >= 0 && count >= 0 && offset + count <= bufferLength, result)"
        ]
    )
    public static func snapshotSliceFits(offset: Int, count: Int, bufferLength: Int) -> Bool {
        offset >= 0 && count >= 0 && offset + count <= bufferLength
    }

    // MARK: - 2. Untrusted Binary Loaders (GGUF Shards, BSKV v2, OECP-1)

    /// Proved multi-shard GGUF shard-count admission (`GGUFFormat+Shards`): accepts strictly `1 <= shardCount <= 64`.
    @Proof(.realizes, .smt2("isValidShardCount"))
    @Spec(
        requires: ["shardCount >= -100", "shardCount <= 1000"],
        ensures: [
            "implies(shardCount < 1 || shardCount > 64, !result)",
            "implies(shardCount >= 1 && shardCount <= 64, result)"
        ]
    )
    public static func isValidShardCount(_ shardCount: Int) -> Bool {
        shardCount >= 1 && shardCount <= 64
    }

    /// Proved `OECP-1` wire-envelope admission: rejects any frame smaller than header+MAC (`40` B) or exceeding `512 MiB`.
    @Proof(.realizes, .smt2("isOecpEnvelopeSizeOk"))
    @Spec(
        requires: ["byteCount >= -1", "byteCount <= 1073741824"],
        ensures: [
            "implies(byteCount < 40 || byteCount > 536870912, !result)",
            "implies(byteCount >= 40 && byteCount <= 536870912, result)"
        ]
    )
    public static func isOecpEnvelopeSizeOk(_ byteCount: Int) -> Bool {
        byteCount >= 40 && byteCount <= 536_870_912
    }

    // MARK: - 3. ANE & CoreML Safety Invariants

    /// Proved ANE decode sequence padding (`S >= 4` and multiple of 4, preventing M5/macOS 27 `0xe00002c2`).
    @Proof(.realizes, .smt2("anePaddedSeqLen"))
    @Spec(
        requires: ["seqLen >= 1", "seqLen <= 65536"],
        ensures: [
            "result >= 4",
            "result >= seqLen",
            "result <= seqLen + 3"
        ]
    )
    public static func anePaddedSeqLen(_ seqLen: Int) -> Int {
        let clamped = seqLen < 4 ? 4 : seqLen
        return ((clamped + 3) / 4) * 4
    }

    /// Proved inverted-polarity 3-flight `ANEWatchdogHandoff` consumer gate:
    /// GPU may consume ANE output ONLY when `abortFlag == 0` AND `timedOut == 0` AND `slot < flightCount`.
    @Proof(.realizes, .smt2("isAneSlotReadableByGpu"))
    @Proof(.realizes, .tla("ANEThreeFlightHandoff!TypeOK"))
    @Proof(.realizes, .tla("ANEThreeFlightHandoff!GpuNeverReadsInvalidSlot"))
    @Proof(.realizes, .tla("ANEThreeFlightHandoff!WatchdogNeverExposesUnwrittenSlot"))
    @Proof(.realizes, .tla("ANEThreeFlightHandoff!BoundedInFlight"))
    @Spec(
        requires: [
            "abortFlag >= 0", "abortFlag <= 1",
            "timedOut >= 0", "timedOut <= 1",
            "slot >= 0", "slot <= 16",
            "flightCount >= 1", "flightCount <= 16"
        ],
        ensures: [
            "implies(abortFlag == 1 || timedOut == 1 || slot >= flightCount, !result)",
            "implies(abortFlag == 0 && timedOut == 0 && slot < flightCount, result)"
        ]
    )
    public static func isAneSlotReadableByGpu(
        abortFlag: Int, timedOut: Int, slot: Int, flightCount: Int
    ) -> Bool {
        abortFlag == 0 && timedOut == 0 && slot < flightCount
    }

    /// Proved 3-flight ring advance (`flightCount` in `1..16`): always wraps strictly within `0 ..< flightCount`.
    @Proof(.realizes, .smt2("flightSlotNext"))
    @Spec(
        requires: [
            "current >= 0", "current < flightCount",
            "flightCount >= 1", "flightCount <= 16"
        ],
        ensures: [
            "result >= 0",
            "result < flightCount",
            "implies(current + 1 == flightCount, result == 0)",
            "implies(current + 1 < flightCount, result == current + 1)"
        ]
    )
    public static func flightSlotNext(current: Int, flightCount: Int) -> Int {
        let next = current + 1
        return next >= flightCount ? 0 : next
    }

    /// Proved Orion `ANECompileBudget` process compile gate (`hardLimit = 115`, guarding Apple's ~119 daemon cliff):
    /// fresh in-process compilation is permitted iff `compiledCount < hardLimit`, while delta reloads never consume budget.
    @Proof(.realizes, .smt2("canCompileAneInProcess"))
    @Spec(
        requires: [
            "compiledCount >= 0", "compiledCount <= 1000",
            "hardLimit >= 1", "hardLimit <= 119"
        ],
        ensures: [
            "implies(compiledCount >= hardLimit, !result)",
            "implies(compiledCount < hardLimit, result)"
        ]
    )
    public static func canCompileAneInProcess(compiledCount: Int, hardLimit: Int) -> Bool {
        compiledCount < hardLimit
    }

    /// Proved `CoreMLDynamicFFN` 32-channel aligned ANE intermediate split clamped within `0 ... totalIntermediate`.
    @Proof(.realizes, .smt2("coreMLAlignedAneChannels"))
    @Spec(
        requires: [
            "requested >= 0", "requested <= 65536",
            "totalIntermediate >= 0", "totalIntermediate <= 65536"
        ],
        ensures: [
            "result >= 0",
            "result <= totalIntermediate",
            "implies(requested == 0 || totalIntermediate == 0, result == 0)"
        ]
    )
    public static func coreMLAlignedAneChannels(requested: Int, totalIntermediate: Int) -> Int {
        guard requested > 0, totalIntermediate > 0 else { return 0 }
        let rounded = ((requested + 31) / 32) * 32
        return rounded > totalIntermediate ? totalIntermediate : rounded
    }

    /// Proved 1 MiB SRAM-cliff ANE projection chunk splitter (`1..=8` chunks).
    @Proof(.realizes, .smt2("aneSplitProjection"))
    @Spec(
        requires: ["weightBytes >= 0", "weightBytes <= 1073741824"],
        ensures: [
            "result >= 1",
            "result <= 8",
            "implies(weightBytes <= 1048576, result == 1)",
            "implies(weightBytes > 4194304, result == 8)"
        ]
    )
    public static func aneSplitProjection(weightBytes: Int) -> Int {
        if weightBytes <= 1_048_576 { return 1 }
        if weightBytes <= 2_097_152 { return 2 }
        if weightBytes <= 4_194_304 { return 4 }
        return 8
    }

    // MARK: - 4. Frontier Models, FastLmHead & Adaptive Speculation

    /// Proved `FastLmHead` candidate count clamping: always in `1 ... vocabSize` and `<= requested`.
    @Proof(.realizes, .smt2("fastLmHeadCandidates"))
    @Spec(
        requires: [
            "requested >= 1", "requested <= 1048576",
            "vocabSize >= 1", "vocabSize <= 1048576"
        ],
        ensures: [
            "result >= 1",
            "result <= vocabSize",
            "result <= requested"
        ]
    )
    public static func fastLmHeadCandidates(requested: Int, vocabSize: Int) -> Int {
        requested < vocabSize ? requested : vocabSize
    }

    /// Proved `NeuralReflex` adaptive speculation draft depth step: output always stays strictly within `minK ... maxK`.
    @Proof(.realizes, .smt2("neuralReflexStep"))
    @Spec(
        requires: [
            "minK >= 0", "maxK >= minK", "maxK <= 32",
            "currentK >= minK", "currentK <= maxK",
            "drafted >= 0", "drafted <= 64",
            "accepted >= 0", "accepted <= drafted"
        ],
        ensures: [
            "result >= minK",
            "result <= maxK"
        ]
    )
    public static func neuralReflexStep(
        currentK: Int, accepted: Int, drafted: Int, minK: Int, maxK: Int
    ) -> Int {
        if drafted == 0 { return currentK }
        if accepted * 4 >= drafted * 3 {
            let step = (accepted == drafted && currentK + 2 <= maxK) ? 2 : 1
            let grown = currentK + step
            return grown > maxK ? maxK : grown
        }
        if accepted == 0 {
            let halved = currentK / 2
            return halved < minK ? minK : halved
        }
        if accepted * 2 < drafted {
            let shrunk = currentK - 1
            return shrunk < minK ? minK : shrunk
        }
        return currentK
    }

    /// Proved `EngramConfig` non-overlapping `int32`-safe head range check: head `[offset, offset + vocabSize)` fits in `tableSize`.
    @Proof(.realizes, .smt2("engramHeadRangeFits"))
    @Spec(
        requires: [
            "offset >= 0", "offset <= 1073741824",
            "vocabSize >= 1", "vocabSize <= 1073741824",
            "tableSize >= 1", "tableSize <= 1073741824"
        ],
        ensures: [
            "implies(offset + vocabSize > tableSize, !result)",
            "implies(offset + vocabSize <= tableSize, result)"
        ]
    )
    public static func engramHeadRangeFits(offset: Int, vocabSize: Int, tableSize: Int) -> Bool {
        offset + vocabSize <= tableSize
    }

    /// Proved `SparseAttentionIndexer` block-selection bound: selected blocks are always in `1 ... totalBlocks`.
    @Proof(.realizes, .smt2("sparseAttentionBlockCount"))
    @Spec(
        requires: [
            "requestedBlocks >= 1", "requestedBlocks <= 65536",
            "totalBlocks >= 1", "totalBlocks <= 65536"
        ],
        ensures: [
            "result >= 1",
            "result <= totalBlocks",
            "result <= requestedBlocks"
        ]
    )
    public static func sparseAttentionBlockCount(requestedBlocks: Int, totalBlocks: Int) -> Int {
        requestedBlocks < totalBlocks ? requestedBlocks : totalBlocks
    }
}
