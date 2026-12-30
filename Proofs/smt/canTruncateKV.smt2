; id: canTruncateKV
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.canTruncateKV(targetLen:evictedCount:residentLen:)
; expect: sat unsat unsat
(set-logic QF_BV)
(declare-const |targetLen| (_ BitVec 64))
(declare-const |evictedCount| (_ BitVec 64))
(declare-const |residentLen| (_ BitVec 64))

; obligation: canTruncateKV_non_vacuity (preconditions of `BasaltFormalContracts.canTruncateKV(targetLen:evictedCount:residentLen:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |targetLen| (_ bv0 64)) (bvsle |targetLen| (_ bv1048576 64)) (bvsge |evictedCount| (_ bv0 64)) (bvsle |evictedCount| (_ bv1048576 64)) (bvsge |residentLen| (_ bv0 64)) (bvsle |residentLen| (_ bv1048576 64))))
(check-sat)
(pop)

; obligation: canTruncateKV_ensures_1 (postcondition `implies(targetLen < evictedCount || targetLen > residentLen, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |targetLen| (_ bv0 64)) (bvsle |targetLen| (_ bv1048576 64)) (bvsge |evictedCount| (_ bv0 64)) (bvsle |evictedCount| (_ bv1048576 64)) (bvsge |residentLen| (_ bv0 64)) (bvsle |residentLen| (_ bv1048576 64))) (not (=> (or (bvslt |targetLen| |evictedCount|) (bvsgt |targetLen| |residentLen|)) (not (and (bvsge |targetLen| |evictedCount|) (bvsle |targetLen| |residentLen|)))))))
(check-sat)
(pop)

; obligation: canTruncateKV_ensures_2 (postcondition `implies(targetLen >= evictedCount && targetLen <= residentLen, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |targetLen| (_ bv0 64)) (bvsle |targetLen| (_ bv1048576 64)) (bvsge |evictedCount| (_ bv0 64)) (bvsle |evictedCount| (_ bv1048576 64)) (bvsge |residentLen| (_ bv0 64)) (bvsle |residentLen| (_ bv1048576 64))) (not (=> (and (bvsge |targetLen| |evictedCount|) (bvsle |targetLen| |residentLen|)) (and (bvsge |targetLen| |evictedCount|) (bvsle |targetLen| |residentLen|))))))
(check-sat)
(pop)
