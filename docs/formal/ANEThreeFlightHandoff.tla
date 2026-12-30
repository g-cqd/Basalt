---- MODULE ANEThreeFlightHandoff ----
\* Formal protocol model of BasaltANE's 3-flight ring handoff (`ANEWatchdogHandoff.swift`,
\* `ANESharedEventPair`, and inverted-polarity atomic `abortFlagsBuffer`).
\*
\* Design invariants modeled:
\*   - Producer submits flights round-robin into `FLIGHTS = 3` ring slots, initializing
\*     `abortFlag[s] = 1` (fail-closed: invalid/pending) before signaling ANE.
\*   - On normal completion, ANE writes valid output (`aneWroteValid[s] = TRUE`), clears
\*     `abortFlag[s] = 0`, and signals `gpuEvent[s]`.
\*   - On watchdog timeout, the watchdog unblocks the waiting GPU via `gpuEvent[s]` while
\*     preserving `abortFlag[s] = 1` so the GPU takes the clean Metal fallback path instead
\*     of reading unwritten/stale ANE output memory.
\*   - `BugDropAbortFlag = TRUE` models the pre-Wave-P0 bug where a watchdog timeout
\*     signals the GPU without keeping `abortFlag[s] = 1` (exposing an unwritten slot).
EXTENDS Naturals, FiniteSets

CONSTANTS FLIGHTS, MaxSeq, BugDropAbortFlag

Slots == 0..(FLIGHTS - 1)

VARIABLES slotState,      \* per slot: "free" | "queued" | "aneDone" | "timedOut" | "gpuReading" | "gpuFallback"
          abortFlag,      \* inverted polarity: 1 = aborted/pending (invalid), 0 = valid ANE output
          aneEvent,       \* producer -> ANE MTLSharedEvent value per slot
          gpuEvent,       \* ANE/watchdog -> GPU MTLSharedEvent value per slot
          aneWroteValid,  \* ghost: TRUE iff ANE actually wrote valid output for the current flight
          nextSlot,       \* round-robin ring index in 0..(FLIGHTS - 1)
          seq             \* monotonic flight sequence counter

vars == <<slotState, abortFlag, aneEvent, gpuEvent, aneWroteValid, nextSlot, seq>>

Init ==
    /\ slotState = [s \in Slots |-> "free"]
    /\ abortFlag = [s \in Slots |-> 1]
    /\ aneEvent = [s \in Slots |-> 0]
    /\ gpuEvent = [s \in Slots |-> 0]
    /\ aneWroteValid = [s \in Slots |-> FALSE]
    /\ nextSlot = 0
    /\ seq = 0

\* Producer submits the next flight into `nextSlot` with fail-closed `abortFlag = 1`.
ProducerSubmit ==
    /\ seq < MaxSeq
    /\ slotState[nextSlot] = "free"
    /\ slotState' = [slotState EXCEPT ![nextSlot] = "queued"]
    /\ abortFlag' = [abortFlag EXCEPT ![nextSlot] = 1]
    /\ aneWroteValid' = [aneWroteValid EXCEPT ![nextSlot] = FALSE]
    /\ aneEvent' = [aneEvent EXCEPT ![nextSlot] = seq + 1]
    /\ nextSlot' = (nextSlot + 1) % FLIGHTS
    /\ seq' = seq + 1
    /\ UNCHANGED gpuEvent

\* ANE finishes executing slot `s`, writes valid output, clears `abortFlag[s] = 0`, and signals GPU.
ANEComplete(s) ==
    /\ slotState[s] = "queued"
    /\ slotState' = [slotState EXCEPT ![s] = "aneDone"]
    /\ aneWroteValid' = [aneWroteValid EXCEPT ![s] = TRUE]
    /\ abortFlag' = [abortFlag EXCEPT ![s] = 0]
    /\ gpuEvent' = [gpuEvent EXCEPT ![s] = aneEvent[s]]
    /\ UNCHANGED <<aneEvent, nextSlot, seq>>

\* Watchdog timeout fires before ANE completes: unblocks GPU via `gpuEvent[s]`.
\* Safe path keeps `abortFlag[s] = 1`; buggy path drops `abortFlag[s]` to `0`.
WatchdogTimeout(s) ==
    /\ slotState[s] = "queued"
    /\ slotState' = [slotState EXCEPT ![s] = "timedOut"]
    /\ abortFlag' = IF BugDropAbortFlag
                       THEN [abortFlag EXCEPT ![s] = 0]
                       ELSE [abortFlag EXCEPT ![s] = 1]
    /\ gpuEvent' = [gpuEvent EXCEPT ![s] = aneEvent[s]]
    /\ UNCHANGED <<aneEvent, aneWroteValid, nextSlot, seq>>

\* GPU waits on `gpuEvent[s] == aneEvent[s]`, then branches strictly on `abortFlag[s]`.
GPUWaitConsume(s) ==
    /\ slotState[s] \in {"aneDone", "timedOut"}
    /\ gpuEvent[s] = aneEvent[s]
    /\ slotState' = [slotState EXCEPT ![s] = IF abortFlag[s] = 0 THEN "gpuReading" ELSE "gpuFallback"]
    /\ UNCHANGED <<abortFlag, aneEvent, gpuEvent, aneWroteValid, nextSlot, seq>>

\* GPU retires slot `s` back to the ring and resets `abortFlag[s] = 1`.
GPURetire(s) ==
    /\ slotState[s] \in {"gpuReading", "gpuFallback"}
    /\ slotState' = [slotState EXCEPT ![s] = "free"]
    /\ abortFlag' = [abortFlag EXCEPT ![s] = 1]
    /\ aneWroteValid' = [aneWroteValid EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<aneEvent, gpuEvent, nextSlot, seq>>

DoneStutter ==
    /\ seq = MaxSeq
    /\ \A s \in Slots : slotState[s] = "free"
    /\ UNCHANGED vars

Next ==
    \/ ProducerSubmit
    \/ \E s \in Slots : ANEComplete(s) \/ WatchdogTimeout(s) \/ GPUWaitConsume(s) \/ GPURetire(s)
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ slotState \in [Slots -> {"free", "queued", "aneDone", "timedOut", "gpuReading", "gpuFallback"}]
    /\ abortFlag \in [Slots -> {0, 1}]
    /\ aneEvent \in [Slots -> 0..MaxSeq]
    /\ gpuEvent \in [Slots -> 0..MaxSeq]
    /\ aneWroteValid \in [Slots -> BOOLEAN]
    /\ nextSlot \in Slots
    /\ seq \in 0..MaxSeq

\* Consumer only reads ANE output memory when `abortFlag[s] == 0` AND ANE actually completed slot `s`.
GpuNeverReadsInvalidSlot ==
    \A s \in Slots : (slotState[s] = "gpuReading") => (abortFlag[s] = 0 /\ aneWroteValid[s])

\* Watchdog timeout unblocks GPU with `abortFlag[s] == 1` so GPU takes the fallback path.
WatchdogNeverExposesUnwrittenSlot ==
    \A s \in Slots : (slotState[s] = "timedOut") => (abortFlag[s] = 1 /\ ~aneWroteValid[s])

\* At most `FLIGHTS` ring slots are ever simultaneously in flight.
BoundedInFlight ==
    Cardinality({s \in Slots : slotState[s] # "free"}) <= FLIGHTS

====
