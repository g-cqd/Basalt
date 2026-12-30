; id: fastLmHeadCandidates
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.fastLmHeadCandidates(requested:vocabSize:)
; expect: sat unsat unsat unsat
(set-logic QF_BV)
(declare-const |requested| (_ BitVec 64))
(declare-const |vocabSize| (_ BitVec 64))

; obligation: fastLmHeadCandidates_non_vacuity (preconditions of `BasaltFormalContracts.fastLmHeadCandidates(requested:vocabSize:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |requested| (_ bv1 64)) (bvsle |requested| (_ bv1048576 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1048576 64))))
(check-sat)
(pop)

; obligation: fastLmHeadCandidates_ensures_1 (postcondition `result >= 1` holds on all exit paths)
(push)
(assert (and (and (bvsge |requested| (_ bv1 64)) (bvsle |requested| (_ bv1048576 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1048576 64))) (not (bvsge (ite (bvslt |requested| |vocabSize|) |requested| |vocabSize|) (_ bv1 64)))))
(check-sat)
(pop)

; obligation: fastLmHeadCandidates_ensures_2 (postcondition `result <= vocabSize` holds on all exit paths)
(push)
(assert (and (and (bvsge |requested| (_ bv1 64)) (bvsle |requested| (_ bv1048576 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1048576 64))) (not (bvsle (ite (bvslt |requested| |vocabSize|) |requested| |vocabSize|) |vocabSize|))))
(check-sat)
(pop)

; obligation: fastLmHeadCandidates_ensures_3 (postcondition `result <= requested` holds on all exit paths)
(push)
(assert (and (and (bvsge |requested| (_ bv1 64)) (bvsle |requested| (_ bv1048576 64)) (bvsge |vocabSize| (_ bv1 64)) (bvsle |vocabSize| (_ bv1048576 64))) (not (bvsle (ite (bvslt |requested| |vocabSize|) |requested| |vocabSize|) |requested|))))
(check-sat)
(pop)
