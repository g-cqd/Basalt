---- MODULE SSDPrefixSnapshotAtomicity ----
\* Formal protocol model of `MetalKeyValueCache.restorePrefixSnapshot` two-phase transactional
\* restoration (`Sources/BasaltMetal/MetalKeyValueCache+Snapshot.swift`) and atomic `O_EXCL -> rename`
\* `BSKV v2` persistence (`Sources/BasaltCore/Cache/SSDPrefixCacheStore.swift`).
\*
\* Design invariants modeled:
\*   - Disk saves write to a private `O_EXCL` temp file (`diskTempState = "writing" -> "complete"`)
\*     and publish atomically via `rename` so readers never observe a half-written `.bskv` snapshot.
\*   - Safe restore (`~BugResetBeforeValidate`): validates all layer bounds, buffer bounds, RHT8
\*     recurrent state, and SHA-256 MAC BEFORE calling `reset()` + `commit()`; any malformed or
\*     tampered snapshot leaves the prior resident GPU KV cache 100% intact.
\*   - Buggy restore (`BugResetBeforeValidate = TRUE`): models the pre-Wave-P10 bug where `reset()`
\*     wiped the resident cache BEFORE validating plane/recurrent bytes, leaving a corrupted cache
\*     on rejection.
EXTENDS Naturals

CONSTANTS MaxVersion, BugResetBeforeValidate

VARIABLES cacheVersion,       \* resident KV snapshot version (0 = empty/wiped, 1..MaxVersion = valid)
          cacheIntact,        \* TRUE iff resident GPU KV cache holds a consistent, uncorrupted state
          restorePhase,       \* "idle" | "validating" | "writing"
          restoreTargetVer,   \* incoming snapshot version being restored
          restoreValid,       \* TRUE iff incoming snapshot passes all bounds + MAC validation checks
          priorVersion,       \* resident KV version captured when restore started
          lastRejected,       \* TRUE iff the most recent completed restore attempt was rejected
          diskTempState,      \* "none" | "writing" | "complete" (O_EXCL staging file)
          diskTempVer,        \* version staged in temp file (0 when none)
          diskPublished,      \* "empty" | "complete" (canonical .bskv file visible on disk)
          diskPublishedVer    \* version visible at canonical .bskv path (0 when empty)

vars == <<cacheVersion, cacheIntact, restorePhase, restoreTargetVer, restoreValid,
          priorVersion, lastRejected, diskTempState, diskTempVer, diskPublished, diskPublishedVer>>

Init ==
    /\ cacheVersion = 1
    /\ cacheIntact = TRUE
    /\ restorePhase = "idle"
    /\ restoreTargetVer = 0
    /\ restoreValid = TRUE
    /\ priorVersion = 1
    /\ lastRejected = FALSE
    /\ diskTempState = "none"
    /\ diskTempVer = 0
    /\ diskPublished = "empty"
    /\ diskPublishedVer = 0

\* Atomic BSKV v2 save: stage into private O_EXCL temp file.
SaveCreateTemp(v) ==
    /\ diskTempState = "none"
    /\ v \in 1..MaxVersion
    /\ diskTempState' = "writing"
    /\ diskTempVer' = v
    /\ UNCHANGED <<cacheVersion, cacheIntact, restorePhase, restoreTargetVer, restoreValid,
                   priorVersion, lastRejected, diskPublished, diskPublishedVer>>

\* Finish writing payload + SHA-256 MAC into temp file before atomic rename.
SaveFinishTemp ==
    /\ diskTempState = "writing"
    /\ diskTempState' = "complete"
    /\ UNCHANGED <<cacheVersion, cacheIntact, restorePhase, restoreTargetVer, restoreValid,
                   priorVersion, lastRejected, diskTempVer, diskPublished, diskPublishedVer>>

\* Crash or disk-full aborts staging temp file without disturbing published snapshot.
SaveAbortTemp ==
    /\ diskTempState \in {"writing", "complete"}
    /\ diskTempState' = "none"
    /\ diskTempVer' = 0
    /\ UNCHANGED <<cacheVersion, cacheIntact, restorePhase, restoreTargetVer, restoreValid,
                   priorVersion, lastRejected, diskPublished, diskPublishedVer>>

\* Atomically publish completed temp file via `rename(tmp, final)`.
SaveAtomicRename ==
    /\ diskTempState = "complete"
    /\ diskPublished' = "complete"
    /\ diskPublishedVer' = diskTempVer
    /\ diskTempState' = "none"
    /\ diskTempVer' = 0
    /\ UNCHANGED <<cacheVersion, cacheIntact, restorePhase, restoreTargetVer, restoreValid,
                   priorVersion, lastRejected>>

\* Begin restoring a valid snapshot of version `v`.
BeginRestoreValid(v) ==
    /\ restorePhase = "idle"
    /\ v \in 1..MaxVersion
    /\ priorVersion' = cacheVersion
    /\ restoreTargetVer' = v
    /\ restoreValid' = TRUE
    /\ lastRejected' = FALSE
    /\ restorePhase' = "validating"
    /\ cacheVersion' = IF BugResetBeforeValidate = TRUE THEN 0 ELSE cacheVersion
    /\ cacheIntact' = IF BugResetBeforeValidate = TRUE THEN FALSE ELSE cacheIntact
    /\ UNCHANGED <<diskTempState, diskTempVer, diskPublished, diskPublishedVer>>

\* Begin restoring a malformed/tampered snapshot of version `v`.
BeginRestoreMalformed(v) ==
    /\ restorePhase = "idle"
    /\ v \in 1..MaxVersion
    /\ priorVersion' = cacheVersion
    /\ restoreTargetVer' = v
    /\ restoreValid' = FALSE
    /\ lastRejected' = FALSE
    /\ restorePhase' = "validating"
    /\ cacheVersion' = IF BugResetBeforeValidate = TRUE THEN 0 ELSE cacheVersion
    /\ cacheIntact' = IF BugResetBeforeValidate = TRUE THEN FALSE ELSE cacheIntact
    /\ UNCHANGED <<diskTempState, diskTempVer, diskPublished, diskPublishedVer>>

\* Phase 1a: validation passes (bounds, RHT8, SHA-256 MAC ok) -> now safe to reset and enter commit phase.
ValidateAccept ==
    /\ restorePhase = "validating"
    /\ restoreValid = TRUE
    /\ restorePhase' = "writing"
    /\ cacheVersion' = 0
    /\ cacheIntact' = FALSE
    /\ lastRejected' = FALSE
    /\ UNCHANGED <<restoreTargetVer, restoreValid, priorVersion, diskTempState, diskTempVer, diskPublished, diskPublishedVer>>

\* Phase 1b: validation fails -> reject cleanly back to idle without mutating resident cache.
ValidateReject ==
    /\ restorePhase = "validating"
    /\ restoreValid = FALSE
    /\ restorePhase' = "idle"
    /\ lastRejected' = TRUE
    /\ UNCHANGED <<cacheVersion, cacheIntact, restoreTargetVer, restoreValid, priorVersion, diskTempState, diskTempVer, diskPublished, diskPublishedVer>>

\* Phase 2: copy validated slices into GPU buffers and commit new resident version.
CommitRestore ==
    /\ restorePhase = "writing"
    /\ cacheVersion' = restoreTargetVer
    /\ cacheIntact' = TRUE
    /\ restorePhase' = "idle"
    /\ lastRejected' = FALSE
    /\ UNCHANGED <<restoreTargetVer, restoreValid, priorVersion, diskTempState, diskTempVer, diskPublished, diskPublishedVer>>

Next ==
    \/ \E v \in 1..MaxVersion : SaveCreateTemp(v) \/ BeginRestoreValid(v) \/ BeginRestoreMalformed(v)
    \/ SaveFinishTemp
    \/ SaveAbortTemp
    \/ SaveAtomicRename
    \/ ValidateAccept
    \/ ValidateReject
    \/ CommitRestore

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ cacheVersion \in 0..MaxVersion
    /\ cacheIntact \in {TRUE, FALSE}
    /\ restorePhase \in {"idle", "validating", "writing"}
    /\ restoreTargetVer \in 0..MaxVersion
    /\ restoreValid \in {TRUE, FALSE}
    /\ priorVersion \in 0..MaxVersion
    /\ lastRejected \in {TRUE, FALSE}
    /\ diskTempState \in {"none", "writing", "complete"}
    /\ diskTempVer \in 0..MaxVersion
    /\ diskPublished \in {"empty", "complete"}
    /\ diskPublishedVer \in 0..MaxVersion

\* Whenever not actively committing a validated restore, the cache is intact; and after any
\* rejected/tampered restore, the prior resident KV version is preserved 100% untouched.
NeverPartialCorruptedCache ==
    /\ ((restorePhase = "idle") => (cacheIntact = TRUE))
    /\ ((restorePhase = "idle" /\ lastRejected = TRUE) => (cacheVersion = priorVersion))

\* Published on-disk `.bskv` file is either absent or a complete valid snapshot (never half-written).
DiskSnapshotAlwaysComplete ==
    \/ (diskPublished = "empty" /\ diskPublishedVer = 0)
    \/ (diskPublished = "complete" /\ diskPublishedVer \in 1..MaxVersion)

====
