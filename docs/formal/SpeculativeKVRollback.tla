---- MODULE SpeculativeKVRollback ----
\* Formal protocol model of Basalt's speculative decoding KV-cache rollback with SWA eviction floor
\* (`DFlash2SpeculativeRunner`, `DFlashSpeculativeDecoder`, `MetalKeyValueCache.truncate`).
\*
\* Protocol cycle:
\*   1. `Draft(k)`: appends `k \in 1..MaxK` speculative draft tokens to the KV cache.
\*   2. `Verify(a)`: target model verifies the block, accepting `a \in 0..drafted` draft tokens
\*      plus 1 target bonus/correction token (`a + 1` total newly committed tokens).
\*   3. `RollbackAndCommit`: truncates the KV cache back to `committed + accepted + 1`
\*      (never below the sliding-window evicted floor `evicted`) and advances `committed`
\*      monotonically, updating SWA eviction when the window exceeds `WindowSize`.
\*   - `BugSkipRollback = TRUE` models forgetting to truncate the KV cache on partial rejection.
EXTENDS Naturals

CONSTANTS MaxK, Capacity, WindowSize, BugSkipRollback

VARIABLES phase,          \* "idle" | "drafted" | "verified"
          committed,      \* total committed tokens accepted so far
          prevCommitted,  \* committed token count prior to the most recent commit (monotonicity witness)
          cacheLen,       \* logical KV cache length
          evicted,        \* sliding-window evicted prefix floor (never truncated below)
          drafted,        \* number of draft tokens in current speculative step
          accepted        \* number of accepted draft tokens in current speculative step

vars == <<phase, committed, prevCommitted, cacheLen, evicted, drafted, accepted>>

Init ==
    /\ phase = "idle"
    /\ committed = 0
    /\ prevCommitted = 0
    /\ cacheLen = 0
    /\ evicted = 0
    /\ drafted = 0
    /\ accepted = 0

\* Append `k` speculative draft tokens when capacity can hold `k` draft tokens + 1 bonus token.
Draft(k) ==
    /\ phase = "idle"
    /\ k \in 1..MaxK
    /\ committed + k + 1 <= Capacity
    /\ cacheLen' = committed + k
    /\ drafted' = k
    /\ accepted' = 0
    /\ phase' = "drafted"
    /\ UNCHANGED <<committed, prevCommitted, evicted>>

\* Target model verifies the drafted block, accepting `a \in 0..drafted` tokens + 1 bonus token.
Verify(a) ==
    /\ phase = "drafted"
    /\ a \in 0..drafted
    /\ accepted' = a
    /\ cacheLen' = committed + drafted + 1
    /\ phase' = "verified"
    /\ UNCHANGED <<committed, prevCommitted, evicted, drafted>>

\* Truncate KV cache back to `committed + accepted + 1` and advance SWA eviction floor.
RollbackAndCommit ==
    /\ phase = "verified"
    /\ LET newCommitted == committed + accepted + 1
       IN /\ prevCommitted' = committed
          /\ committed' = newCommitted
          /\ evicted' = IF newCommitted > WindowSize
                           THEN newCommitted - WindowSize
                           ELSE evicted
          /\ cacheLen' = IF BugSkipRollback /\ accepted < drafted
                            THEN cacheLen
                            ELSE newCommitted
    /\ drafted' = 0
    /\ accepted' = 0
    /\ phase' = "idle"

DoneStutter ==
    /\ phase = "idle"
    /\ committed + 2 > Capacity
    /\ UNCHANGED vars

Next ==
    \/ \E k \in 1..MaxK : Draft(k)
    \/ \E a \in 0..MaxK : Verify(a)
    \/ RollbackAndCommit
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ phase \in {"idle", "drafted", "verified"}
    /\ committed \in 0..Capacity
    /\ prevCommitted \in 0..Capacity
    /\ cacheLen \in 0..Capacity
    /\ evicted \in 0..Capacity
    /\ drafted \in 0..MaxK
    /\ accepted \in 0..MaxK
    /\ accepted <= drafted

\* Whenever not mid-speculation, KV cache length matches committed length exactly.
CacheMatchesCommittedLen ==
    (phase = "idle") => (cacheLen = committed)

\* Rollback and eviction never leave `cacheLen` or `committed` below the evicted SWA floor.
NeverTruncatesBelowEvicted ==
    /\ evicted <= cacheLen
    /\ evicted <= committed

\* Committed token count advances monotonically (`committed >= prevCommitted`).
MonotonicCommitted ==
    committed >= prevCommitted

====
