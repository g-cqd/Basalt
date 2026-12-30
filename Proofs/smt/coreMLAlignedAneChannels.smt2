; id: coreMLAlignedAneChannels
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.coreMLAlignedAneChannels(requested:totalIntermediate:)
; expect: sat unsat unsat unsat unsat unsat unsat
(set-logic QF_BV)
(declare-const |requested| (_ BitVec 64))
(declare-const |totalIntermediate| (_ BitVec 64))

; obligation: coreMLAlignedAneChannels_non_vacuity (preconditions of `BasaltFormalContracts.coreMLAlignedAneChannels(requested:totalIntermediate:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))))
(check-sat)
(pop)

; obligation: coreMLAlignedAneChannels_trap-freedom_1 (checked `+` does not overflow)
(push)
(assert (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64)))) (not (= (bvadd ((_ sign_extend 1) |requested|) ((_ sign_extend 1) (_ bv31 64))) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |requested|) ((_ sign_extend 1) (_ bv31 64)))))))))
(check-sat)
(pop)

; obligation: coreMLAlignedAneChannels_trap-freedom_2 (checked `/` has non-zero divisor and no MIN / -1 overflow)
(push)
(assert (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64)))) (not (and (not (= (_ bv32 64) (_ bv0 64))) (not (and (= (bvadd |requested| (_ bv31 64)) #x8000000000000000) (= (_ bv32 64) (bvneg (_ bv1 64)))))))))
(check-sat)
(pop)

; obligation: coreMLAlignedAneChannels_trap-freedom_3 (checked `*` does not overflow)
(push)
(assert (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64)))) (not (= (bvmul ((_ sign_extend 64) (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64))) ((_ sign_extend 64) (_ bv32 64))) ((_ sign_extend 64) ((_ extract 63 0) (bvmul ((_ sign_extend 64) (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64))) ((_ sign_extend 64) (_ bv32 64)))))))))
(check-sat)
(pop)

; obligation: coreMLAlignedAneChannels_ensures_1 (postcondition `result >= 0` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (not (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64))))) (not (bvsge (_ bv0 64) (_ bv0 64)))) (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64)))) (not (bvsge (ite (bvsgt (bvmul (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64)) (_ bv32 64)) |totalIntermediate|) |totalIntermediate| (bvmul (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64)) (_ bv32 64))) (_ bv0 64))))))
(check-sat)
(pop)

; obligation: coreMLAlignedAneChannels_ensures_2 (postcondition `result <= totalIntermediate` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (not (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64))))) (not (bvsle (_ bv0 64) |totalIntermediate|))) (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64)))) (not (bvsle (ite (bvsgt (bvmul (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64)) (_ bv32 64)) |totalIntermediate|) |totalIntermediate| (bvmul (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64)) (_ bv32 64))) |totalIntermediate|)))))
(check-sat)
(pop)

; obligation: coreMLAlignedAneChannels_ensures_3 (postcondition `implies(requested == 0 || totalIntermediate == 0, result == 0)` holds on all exit paths)
(push)
(assert (or (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (not (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64))))) (not (=> (or (= |requested| (_ bv0 64)) (= |totalIntermediate| (_ bv0 64))) (= (_ bv0 64) (_ bv0 64))))) (and (and (and (bvsge |requested| (_ bv0 64)) (bvsle |requested| (_ bv65536 64)) (bvsge |totalIntermediate| (_ bv0 64)) (bvsle |totalIntermediate| (_ bv65536 64))) (and (bvsgt |requested| (_ bv0 64)) (bvsgt |totalIntermediate| (_ bv0 64)))) (not (=> (or (= |requested| (_ bv0 64)) (= |totalIntermediate| (_ bv0 64))) (= (ite (bvsgt (bvmul (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64)) (_ bv32 64)) |totalIntermediate|) |totalIntermediate| (bvmul (bvsdiv (bvadd |requested| (_ bv31 64)) (_ bv32 64)) (_ bv32 64))) (_ bv0 64)))))))
(check-sat)
(pop)
