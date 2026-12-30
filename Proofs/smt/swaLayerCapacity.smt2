; id: swaLayerCapacity
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.swaLayerCapacity(isLocal:fullCapacity:slidingWindow:)
; expect: sat unsat unsat unsat unsat
(set-logic QF_BV)
(declare-const |isLocal| (_ BitVec 64))
(declare-const |fullCapacity| (_ BitVec 64))
(declare-const |slidingWindow| (_ BitVec 64))

; obligation: swaLayerCapacity_non_vacuity (preconditions of `BasaltFormalContracts.swaLayerCapacity(isLocal:fullCapacity:slidingWindow:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))))
(check-sat)
(pop)

; obligation: swaLayerCapacity_ensures_1 (postcondition `result >= 1` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64)))) (not (bvsge |fullCapacity| (_ bv1 64)))) (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (not (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64))))) (not (bvsge (ite (bvslt |slidingWindow| |fullCapacity|) |slidingWindow| |fullCapacity|) (_ bv1 64))))))
(check-sat)
(pop)

; obligation: swaLayerCapacity_ensures_2 (postcondition `result <= fullCapacity` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64)))) (not (bvsle |fullCapacity| |fullCapacity|))) (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (not (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64))))) (not (bvsle (ite (bvslt |slidingWindow| |fullCapacity|) |slidingWindow| |fullCapacity|) |fullCapacity|)))))
(check-sat)
(pop)

; obligation: swaLayerCapacity_ensures_3 (postcondition `implies(isLocal == 0 || slidingWindow == 0, result == fullCapacity)` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64)))) (not (=> (or (= |isLocal| (_ bv0 64)) (= |slidingWindow| (_ bv0 64))) (= |fullCapacity| |fullCapacity|)))) (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (not (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64))))) (not (=> (or (= |isLocal| (_ bv0 64)) (= |slidingWindow| (_ bv0 64))) (= (ite (bvslt |slidingWindow| |fullCapacity|) |slidingWindow| |fullCapacity|) |fullCapacity|))))))
(check-sat)
(pop)

; obligation: swaLayerCapacity_ensures_4 (postcondition `implies(isLocal == 1 && slidingWindow > 0 && slidingWindow < fullCapacity, result == slidingWindow)` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64)))) (not (=> (and (and (= |isLocal| (_ bv1 64)) (bvsgt |slidingWindow| (_ bv0 64))) (bvslt |slidingWindow| |fullCapacity|)) (= |fullCapacity| |slidingWindow|)))) (and (and (and (bvsge |isLocal| (_ bv0 64)) (bvsle |isLocal| (_ bv1 64)) (bvsge |fullCapacity| (_ bv1 64)) (bvsle |fullCapacity| (_ bv1048576 64)) (bvsge |slidingWindow| (_ bv0 64)) (bvsle |slidingWindow| (_ bv1048576 64))) (not (or (= |isLocal| (_ bv0 64)) (bvsle |slidingWindow| (_ bv0 64))))) (not (=> (and (and (= |isLocal| (_ bv1 64)) (bvsgt |slidingWindow| (_ bv0 64))) (bvslt |slidingWindow| |fullCapacity|)) (= (ite (bvslt |slidingWindow| |fullCapacity|) |slidingWindow| |fullCapacity|) |slidingWindow|))))))
(check-sat)
(pop)
