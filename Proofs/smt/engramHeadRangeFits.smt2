; id: engramHeadRangeFits
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.engramHeadRangeFits(offset:vocabSize:tableSize:)
; expect: sat unsat unsat unsat unsat unsat
(set-logic QF_BV)
(declare-const |offset| (_ BitVec 64))
(declare-const |vocabSize| (_ BitVec 64))
(declare-const |tableSize| (_ BitVec 64))

; obligation: engramHeadRangeFits_non_vacuity (preconditions of `BasaltFormalContracts.engramHeadRangeFits(offset:vocabSize:tableSize:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |offset| (_ bv0 64)) (bvsle |offset| (_ bv1073741824 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1073741824 64)) (bvsge |tableSize| (_ bv1 64)) (bvsle |tableSize| (_ bv1073741824 64))))
(check-sat)
(pop)

; obligation: engramHeadRangeFits_trap-freedom_1 (checked `+` does not overflow)
(push)
(assert (and (and (bvsge |offset| (_ bv0 64)) (bvsle |offset| (_ bv1073741824 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1073741824 64)) (bvsge |tableSize| (_ bv1 64)) (bvsle |tableSize| (_ bv1073741824 64))) (not (= (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |vocabSize|)) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |vocabSize|))))))))
(check-sat)
(pop)

; obligation: engramHeadRangeFits_ensures_1 (postcondition `implies(offset + vocabSize > tableSize, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |offset| (_ bv0 64)) (bvsle |offset| (_ bv1073741824 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1073741824 64)) (bvsge |tableSize| (_ bv1 64)) (bvsle |tableSize| (_ bv1073741824 64))) (not (=> (bvsgt (bvadd |offset| |vocabSize|) |tableSize|) (not (bvsle (bvadd |offset| |vocabSize|) |tableSize|))))))
(check-sat)
(pop)

; obligation: engramHeadRangeFits_ensures_2 (postcondition `implies(offset + vocabSize <= tableSize, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |offset| (_ bv0 64)) (bvsle |offset| (_ bv1073741824 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1073741824 64)) (bvsge |tableSize| (_ bv1 64)) (bvsle |tableSize| (_ bv1073741824 64))) (not (=> (bvsle (bvadd |offset| |vocabSize|) |tableSize|) (bvsle (bvadd |offset| |vocabSize|) |tableSize|)))))
(check-sat)
(pop)

; obligation: engramHeadRangeFits_trap-freedom_2 (checked `+` does not overflow)
(push)
(assert (and (and (bvsge |offset| (_ bv0 64)) (bvsle |offset| (_ bv1073741824 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1073741824 64)) (bvsge |tableSize| (_ bv1 64)) (bvsle |tableSize| (_ bv1073741824 64))) (not (= (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |vocabSize|)) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |vocabSize|))))))))
(check-sat)
(pop)

; obligation: engramHeadRangeFits_trap-freedom_3 (checked `+` does not overflow)
(push)
(assert (and (and (bvsge |offset| (_ bv0 64)) (bvsle |offset| (_ bv1073741824 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1073741824 64)) (bvsge |tableSize| (_ bv1 64)) (bvsle |tableSize| (_ bv1073741824 64))) (not (= (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |vocabSize|)) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |vocabSize|))))))))
(check-sat)
(pop)
