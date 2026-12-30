; id: isAneSlotReadableByGpu
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.isAneSlotReadableByGpu(abortFlag:timedOut:slot:flightCount:)
; expect: sat unsat unsat
(set-logic QF_BV)
(declare-const |abortFlag| (_ BitVec 64))
(declare-const |timedOut| (_ BitVec 64))
(declare-const |slot| (_ BitVec 64))
(declare-const |flightCount| (_ BitVec 64))

; obligation: isAneSlotReadableByGpu_non_vacuity (preconditions of `BasaltFormalContracts.isAneSlotReadableByGpu(abortFlag:timedOut:slot:flightCount:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |abortFlag| (_ bv0 64)) (bvsle |abortFlag| (_ bv1 64)) (bvsge |timedOut| (_ bv0 64)) (bvsle |timedOut| (_ bv1 64)) (bvsge |slot| (_ bv0 64)) (bvsle |slot| (_ bv16 64)) (bvsge |flightCount| (_ bv1 64)) (bvsle |flightCount| (_ bv16 64))))
(check-sat)
(pop)

; obligation: isAneSlotReadableByGpu_ensures_1 (postcondition `implies(abortFlag == 1 || timedOut == 1 || slot >= flightCount, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |abortFlag| (_ bv0 64)) (bvsle |abortFlag| (_ bv1 64)) (bvsge |timedOut| (_ bv0 64)) (bvsle |timedOut| (_ bv1 64)) (bvsge |slot| (_ bv0 64)) (bvsle |slot| (_ bv16 64)) (bvsge |flightCount| (_ bv1 64)) (bvsle |flightCount| (_ bv16 64))) (not (=> (or (or (= |abortFlag| (_ bv1 64)) (= |timedOut| (_ bv1 64))) (bvsge |slot| |flightCount|)) (not (and (and (= |abortFlag| (_ bv0 64)) (= |timedOut| (_ bv0 64))) (bvslt |slot| |flightCount|)))))))
(check-sat)
(pop)

; obligation: isAneSlotReadableByGpu_ensures_2 (postcondition `implies(abortFlag == 0 && timedOut == 0 && slot < flightCount, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |abortFlag| (_ bv0 64)) (bvsle |abortFlag| (_ bv1 64)) (bvsge |timedOut| (_ bv0 64)) (bvsle |timedOut| (_ bv1 64)) (bvsge |slot| (_ bv0 64)) (bvsle |slot| (_ bv16 64)) (bvsge |flightCount| (_ bv1 64)) (bvsle |flightCount| (_ bv16 64))) (not (=> (and (and (= |abortFlag| (_ bv0 64)) (= |timedOut| (_ bv0 64))) (bvslt |slot| |flightCount|)) (and (and (= |abortFlag| (_ bv0 64)) (= |timedOut| (_ bv0 64))) (bvslt |slot| |flightCount|))))))
(check-sat)
(pop)
