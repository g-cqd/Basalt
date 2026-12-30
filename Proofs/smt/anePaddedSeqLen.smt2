; id: anePaddedSeqLen
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.anePaddedSeqLen(_:)
; expect: sat unsat unsat unsat unsat unsat unsat unsat
(set-logic QF_BV)
(declare-const |seqLen| (_ BitVec 64))

; obligation: anePaddedSeqLen_non_vacuity (preconditions of `BasaltFormalContracts.anePaddedSeqLen(_:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_trap-freedom_1 (checked `+` does not overflow)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (= (bvadd ((_ sign_extend 1) (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|)) ((_ sign_extend 1) (_ bv3 64))) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|)) ((_ sign_extend 1) (_ bv3 64)))))))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_trap-freedom_2 (checked `/` has non-zero divisor and no MIN / -1 overflow)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (and (not (= (_ bv4 64) (_ bv0 64))) (not (and (= (bvadd (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|) (_ bv3 64)) #x8000000000000000) (= (_ bv4 64) (bvneg (_ bv1 64)))))))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_trap-freedom_3 (checked `*` does not overflow)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (= (bvmul ((_ sign_extend 64) (bvsdiv (bvadd (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|) (_ bv3 64)) (_ bv4 64))) ((_ sign_extend 64) (_ bv4 64))) ((_ sign_extend 64) ((_ extract 63 0) (bvmul ((_ sign_extend 64) (bvsdiv (bvadd (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|) (_ bv3 64)) (_ bv4 64))) ((_ sign_extend 64) (_ bv4 64)))))))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_ensures_1 (postcondition `result >= 4` holds on all exit paths)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (bvsge (bvmul (bvsdiv (bvadd (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|) (_ bv3 64)) (_ bv4 64)) (_ bv4 64)) (_ bv4 64)))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_ensures_2 (postcondition `result >= seqLen` holds on all exit paths)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (bvsge (bvmul (bvsdiv (bvadd (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|) (_ bv3 64)) (_ bv4 64)) (_ bv4 64)) |seqLen|))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_ensures_3 (postcondition `result <= seqLen + 3` holds on all exit paths)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (bvsle (bvmul (bvsdiv (bvadd (ite (bvslt |seqLen| (_ bv4 64)) (_ bv4 64) |seqLen|) (_ bv3 64)) (_ bv4 64)) (_ bv4 64)) (bvadd |seqLen| (_ bv3 64))))))
(check-sat)
(pop)

; obligation: anePaddedSeqLen_trap-freedom_4 (checked `+` does not overflow)
(push)
(assert (and (and (bvsge |seqLen| (_ bv1 64)) (bvsle |seqLen| (_ bv65536 64))) (not (= (bvadd ((_ sign_extend 1) |seqLen|) ((_ sign_extend 1) (_ bv3 64))) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |seqLen|) ((_ sign_extend 1) (_ bv3 64)))))))))
(check-sat)
(pop)
