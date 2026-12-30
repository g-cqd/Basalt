; id: canCompileAneInProcess
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.canCompileAneInProcess(compiledCount:hardLimit:)
; expect: sat unsat unsat
(set-logic QF_BV)
(declare-const |compiledCount| (_ BitVec 64))
(declare-const |hardLimit| (_ BitVec 64))

; obligation: canCompileAneInProcess_non_vacuity (preconditions of `BasaltFormalContracts.canCompileAneInProcess(compiledCount:hardLimit:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |compiledCount| (_ bv0 64)) (bvsle |compiledCount| (_ bv1000 64)) (bvsge |hardLimit| (_ bv1 64)) (bvsle |hardLimit| (_ bv119 64))))
(check-sat)
(pop)

; obligation: canCompileAneInProcess_ensures_1 (postcondition `implies(compiledCount >= hardLimit, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |compiledCount| (_ bv0 64)) (bvsle |compiledCount| (_ bv1000 64)) (bvsge |hardLimit| (_ bv1 64)) (bvsle |hardLimit| (_ bv119 64))) (not (=> (bvsge |compiledCount| |hardLimit|) (not (bvslt |compiledCount| |hardLimit|))))))
(check-sat)
(pop)

; obligation: canCompileAneInProcess_ensures_2 (postcondition `implies(compiledCount < hardLimit, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |compiledCount| (_ bv0 64)) (bvsle |compiledCount| (_ bv1000 64)) (bvsge |hardLimit| (_ bv1 64)) (bvsle |hardLimit| (_ bv119 64))) (not (=> (bvslt |compiledCount| |hardLimit|) (bvslt |compiledCount| |hardLimit|)))))
(check-sat)
(pop)
