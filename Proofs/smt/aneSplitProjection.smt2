; id: aneSplitProjection
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.aneSplitProjection(weightBytes:)
; expect: sat unsat unsat unsat unsat
(set-logic QF_BV)
(declare-const |weightBytes| (_ BitVec 64))

; obligation: aneSplitProjection_non_vacuity (preconditions of `BasaltFormalContracts.aneSplitProjection(weightBytes:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))))
(check-sat)
(pop)

; obligation: aneSplitProjection_ensures_1 (postcondition `result >= 1` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (bvsle |weightBytes| (_ bv1048576 64))) (not (bvsge (_ bv1 64) (_ bv1 64)))) (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (bvsle |weightBytes| (_ bv2097152 64))) (not (bvsge (_ bv2 64) (_ bv1 64)))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (bvsle |weightBytes| (_ bv4194304 64))) (not (bvsge (_ bv4 64) (_ bv1 64)))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (not (bvsle |weightBytes| (_ bv4194304 64)))) (not (bvsge (_ bv8 64) (_ bv1 64))))))
(check-sat)
(pop)

; obligation: aneSplitProjection_ensures_2 (postcondition `result <= 8` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (bvsle |weightBytes| (_ bv1048576 64))) (not (bvsle (_ bv1 64) (_ bv8 64)))) (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (bvsle |weightBytes| (_ bv2097152 64))) (not (bvsle (_ bv2 64) (_ bv8 64)))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (bvsle |weightBytes| (_ bv4194304 64))) (not (bvsle (_ bv4 64) (_ bv8 64)))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (not (bvsle |weightBytes| (_ bv4194304 64)))) (not (bvsle (_ bv8 64) (_ bv8 64))))))
(check-sat)
(pop)

; obligation: aneSplitProjection_ensures_3 (postcondition `implies(weightBytes <= 1048576, result == 1)` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (bvsle |weightBytes| (_ bv1048576 64))) (not (=> (bvsle |weightBytes| (_ bv1048576 64)) (= (_ bv1 64) (_ bv1 64))))) (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (bvsle |weightBytes| (_ bv2097152 64))) (not (=> (bvsle |weightBytes| (_ bv1048576 64)) (= (_ bv2 64) (_ bv1 64))))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (bvsle |weightBytes| (_ bv4194304 64))) (not (=> (bvsle |weightBytes| (_ bv1048576 64)) (= (_ bv4 64) (_ bv1 64))))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (not (bvsle |weightBytes| (_ bv4194304 64)))) (not (=> (bvsle |weightBytes| (_ bv1048576 64)) (= (_ bv8 64) (_ bv1 64)))))))
(check-sat)
(pop)

; obligation: aneSplitProjection_ensures_4 (postcondition `implies(weightBytes > 4194304, result == 8)` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (bvsle |weightBytes| (_ bv1048576 64))) (not (=> (bvsgt |weightBytes| (_ bv4194304 64)) (= (_ bv1 64) (_ bv8 64))))) (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (bvsle |weightBytes| (_ bv2097152 64))) (not (=> (bvsgt |weightBytes| (_ bv4194304 64)) (= (_ bv2 64) (_ bv8 64))))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (bvsle |weightBytes| (_ bv4194304 64))) (not (=> (bvsgt |weightBytes| (_ bv4194304 64)) (= (_ bv4 64) (_ bv8 64))))) (and (and (and (and (and (bvsge |weightBytes| (_ bv0 64)) (bvsle |weightBytes| (_ bv1073741824 64))) (not (bvsle |weightBytes| (_ bv1048576 64)))) (not (bvsle |weightBytes| (_ bv2097152 64)))) (not (bvsle |weightBytes| (_ bv4194304 64)))) (not (=> (bvsgt |weightBytes| (_ bv4194304 64)) (= (_ bv8 64) (_ bv8 64)))))))
(check-sat)
(pop)
