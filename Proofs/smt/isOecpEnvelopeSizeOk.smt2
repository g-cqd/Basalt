; id: isOecpEnvelopeSizeOk
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.isOecpEnvelopeSizeOk(_:)
; expect: sat unsat unsat
(set-logic QF_BV)
(declare-const |byteCount| (_ BitVec 64))

; obligation: isOecpEnvelopeSizeOk_non_vacuity (preconditions of `BasaltFormalContracts.isOecpEnvelopeSizeOk(_:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |byteCount| (bvneg (_ bv1 64))) (bvsle |byteCount| (_ bv1073741824 64))))
(check-sat)
(pop)

; obligation: isOecpEnvelopeSizeOk_ensures_1 (postcondition `implies(byteCount < 40 || byteCount > 536870912, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |byteCount| (bvneg (_ bv1 64))) (bvsle |byteCount| (_ bv1073741824 64))) (not (=> (or (bvslt |byteCount| (_ bv40 64)) (bvsgt |byteCount| (_ bv536870912 64))) (not (and (bvsge |byteCount| (_ bv40 64)) (bvsle |byteCount| (_ bv536870912 64))))))))
(check-sat)
(pop)

; obligation: isOecpEnvelopeSizeOk_ensures_2 (postcondition `implies(byteCount >= 40 && byteCount <= 536870912, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |byteCount| (bvneg (_ bv1 64))) (bvsle |byteCount| (_ bv1073741824 64))) (not (=> (and (bvsge |byteCount| (_ bv40 64)) (bvsle |byteCount| (_ bv536870912 64))) (and (bvsge |byteCount| (_ bv40 64)) (bvsle |byteCount| (_ bv536870912 64)))))))
(check-sat)
(pop)
