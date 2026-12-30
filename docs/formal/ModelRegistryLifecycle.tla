---- MODULE ModelRegistryLifecycle ----
\* Formal protocol model of `BasaltModelRegistry.session(for:)` per-ID in-flight Task coalescing,
\* LRU eviction, and explicit `unload()` lifecycle (`Sources/BasaltEngine/BasaltModelRegistry.swift`).
\*
\* Design invariants modeled:
\*   - Multiple concurrent callers (`Callers`) may request any model (`Models`) simultaneously.
\*   - Safe path (`~BugNoCoalescing`): `inFlight[m]` tracks the single in-flight load Task for
\*     model `m`; concurrent callers await `inFlight[m]` instead of launching a duplicate multi-GiB
\*     load, and any eviction or defensive duplicate path explicitly unloads the replaced session.
\*   - Buggy path (`BugNoCoalescing = TRUE`): models the pre-Wave-P10 actor reentrancy bug where
\*     a second caller starts a duplicate `BasaltEngineSession` load across the `await` suspension
\*     point and silently overwrites `loaded[m]` without unloading the prior session (leaking RAM).
EXTENDS Naturals, FiniteSets

CONSTANTS Callers, Models, MaxLoaded, MaxSessions, BugNoCoalescing

VARIABLES loaded,           \* [Models -> 0..MaxSessions]: resident session ID or 0 if unloaded
          inFlight,         \* [Models -> 0..MaxSessions]: single coalesced in-flight session ID or 0
          nextSid,          \* next fresh session ID to allocate (1..MaxSessions + 1)
          liveSessions,     \* subset of 1..MaxSessions created and not yet explicitly unloaded
          unloadedSessions, \* subset of 1..MaxSessions explicitly released via unload()
          callerState,      \* [Callers -> {"idle", "loading", "awaiting", "done"}]
          callerModel,      \* [Callers -> Models]
          callerSid         \* [Callers -> 0..MaxSessions]

vars == <<loaded, inFlight, nextSid, liveSessions, unloadedSessions,
          callerState, callerModel, callerSid>>

LoadedModels == {m \in Models : loaded[m] # 0}

Init ==
    /\ loaded = [m \in Models |-> 0]
    /\ inFlight = [m \in Models |-> 0]
    /\ nextSid = 1
    /\ liveSessions = {}
    /\ unloadedSessions = {}
    /\ callerState = [c \in Callers |-> "idle"]
    /\ callerModel = [c \in Callers |-> CHOOSE m \in Models : TRUE]
    /\ callerSid = [c \in Callers |-> 0]

\* Fast path: model `m` is already resident in `loaded[m]`.
RequestHit(c, m) ==
    /\ callerState[c] = "idle"
    /\ loaded[m] # 0
    /\ callerState' = [callerState EXCEPT ![c] = "done"]
    /\ callerModel' = [callerModel EXCEPT ![c] = m]
    /\ callerSid' = [callerSid EXCEPT ![c] = loaded[m]]
    /\ UNCHANGED <<loaded, inFlight, nextSid, liveSessions, unloadedSessions>>

\* Coalesced path (`~BugNoCoalescing`): join an already in-flight load Task for `m`.
RequestCoalesce(c, m) ==
    /\ ~BugNoCoalescing
    /\ callerState[c] = "idle"
    /\ loaded[m] = 0
    /\ inFlight[m] # 0
    /\ callerState' = [callerState EXCEPT ![c] = "awaiting"]
    /\ callerModel' = [callerModel EXCEPT ![c] = m]
    /\ callerSid' = [callerSid EXCEPT ![c] = inFlight[m]]
    /\ UNCHANGED <<loaded, inFlight, nextSid, liveSessions, unloadedSessions>>

\* Slow path: start loading a new session for `m` across an actor suspension point.
RequestStartLoad(c, m) ==
    /\ callerState[c] = "idle"
    /\ loaded[m] = 0
    /\ (BugNoCoalescing \/ inFlight[m] = 0)
    /\ nextSid <= MaxSessions
    /\ LET sid == nextSid
       IN /\ liveSessions' = liveSessions \cup {sid}
          /\ nextSid' = nextSid + 1
          /\ callerState' = [callerState EXCEPT ![c] = "loading"]
          /\ callerModel' = [callerModel EXCEPT ![c] = m]
          /\ callerSid' = [callerSid EXCEPT ![c] = sid]
          /\ inFlight' = IF BugNoCoalescing
                            THEN inFlight
                            ELSE [inFlight EXCEPT ![m] = sid]
    /\ UNCHANGED <<loaded, unloadedSessions>>

\* Completion of an async `BasaltEngineSession(...)` load for caller `c`.
FinishLoad(c) ==
    /\ callerState[c] = "loading"
    /\ LET m == callerModel[c]
       IN LET sid == callerSid[c]
          IN IF BugNoCoalescing
             THEN \* Pre-Wave-P10 bug: overwrites `loaded[m]` without unloading prior resident session!
                  /\ loaded' = [loaded EXCEPT ![m] = sid]
                  /\ callerState' = [callerState EXCEPT ![c] = "done"]
                  /\ UNCHANGED <<inFlight, nextSid, liveSessions, unloadedSessions, callerModel, callerSid>>
             ELSE /\ inFlight' = [inFlight EXCEPT ![m] = 0]
                  /\ callerState' = [callerState EXCEPT ![c] = "done"]
                  /\ IF loaded[m] # 0
                     THEN \* Defensive guard: keep existing resident slot and explicitly unload duplicate.
                          /\ liveSessions' = liveSessions \ {sid}
                          /\ unloadedSessions' = unloadedSessions \cup {sid}
                          /\ loaded' = loaded
                     ELSE IF Cardinality(LoadedModels) >= MaxLoaded
                     THEN \* Evict a resident victim cleanly (unloading it) before inserting `sid`.
                          \E victim \in LoadedModels :
                             /\ liveSessions' = liveSessions \ {loaded[victim]}
                             /\ unloadedSessions' = unloadedSessions \cup {loaded[victim]}
                             /\ LET cleared == [loaded EXCEPT ![victim] = 0]
                                IN loaded' = [cleared EXCEPT ![m] = sid]
                     ELSE /\ loaded' = [loaded EXCEPT ![m] = sid]
                          /\ UNCHANGED <<liveSessions, unloadedSessions>>
                  /\ UNCHANGED <<nextSid, callerModel, callerSid>>

\* A coalesced waiter resumes once the single in-flight Task for `m` has completed.
FinishAwait(c) ==
    /\ callerState[c] = "awaiting"
    /\ inFlight[callerModel[c]] = 0
    /\ callerState' = [callerState EXCEPT ![c] = "done"]
    /\ UNCHANGED <<loaded, inFlight, nextSid, liveSessions, unloadedSessions, callerModel, callerSid>>

\* Explicit LRU / TTL eviction of a resident model `m` with proper `unload()`.
EvictModel(m) ==
    /\ loaded[m] # 0
    /\ LET oldSid == loaded[m]
       IN /\ loaded' = [loaded EXCEPT ![m] = 0]
          /\ liveSessions' = liveSessions \ {oldSid}
          /\ unloadedSessions' = unloadedSessions \cup {oldSid}
    /\ UNCHANGED <<inFlight, nextSid, callerState, callerModel, callerSid>>

DoneStutter ==
    /\ \A c \in Callers : callerState[c] = "done" \/ (callerState[c] = "idle" /\ nextSid > MaxSessions /\ \A m \in Models : loaded[m] = 0 /\ inFlight[m] = 0)
    /\ UNCHANGED vars

Next ==
    \/ \E c \in Callers : \E m \in Models : RequestHit(c, m) \/ RequestCoalesce(c, m) \/ RequestStartLoad(c, m)
    \/ \E c \in Callers : FinishLoad(c) \/ FinishAwait(c)
    \/ \E m \in Models : EvictModel(m)
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ loaded \in [Models -> 0..MaxSessions]
    /\ inFlight \in [Models -> 0..MaxSessions]
    /\ nextSid \in 1..(MaxSessions + 1)
    /\ liveSessions \subseteq 1..MaxSessions
    /\ unloadedSessions \subseteq 1..MaxSessions
    /\ liveSessions \cap unloadedSessions = {}
    /\ callerState \in [Callers -> {"idle", "loading", "awaiting", "done"}]
    /\ callerModel \in [Callers -> Models]
    /\ callerSid \in [Callers -> 0..MaxSessions]

\* At most one caller may concurrently load any given model ID.
AtMostOneInFlightLoadPerModel ==
    \A m \in Models :
        Cardinality({c \in Callers : callerState[c] = "loading" /\ callerModel[c] = m}) <= 1

\* Every live (not yet unloaded) session is either resident in `loaded` or actively being loaded;
\* no session is ever silently overwritten and orphaned without `unload()`.
ZeroLeakedSessions ==
    \A s \in liveSessions :
        (\E m \in Models : loaded[m] = s)
        \/ (\E c \in Callers : callerState[c] = "loading" /\ callerSid[c] = s)

====
