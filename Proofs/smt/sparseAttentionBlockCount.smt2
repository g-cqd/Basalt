; id: sparseAttentionBlockCount
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.sparseAttentionBlockCount(requestedBlocks:totalBlocks:)
; expect: sat unsat unsat unsat
(set-logic QF_BV)
(declare-const |requestedBlocks| (_ BitVec 64))
(declare-const |totalBlocks| (_ BitVec 64))

; obligation: sparseAttentionBlockCount_non_vacuity (preconditions of `BasaltFormalContracts.sparseAttentionBlockCount(requestedBlocks:totalBlocks:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |requestedBlocks| (_ bv1 64)) (bvsle |requestedBlocks| (_ bv65536 64)) (bvsge |totalBlocks| (_ bv1 64)) (bvsle |totalBlocks| (_ bv65536 64))))
(check-sat)
(pop)

; obligation: sparseAttentionBlockCount_ensures_1 (postcondition `result >= 1` holds on all exit paths)
(push)
(assert (and (and (bvsge |requestedBlocks| (_ bv1 64)) (bvsle |requestedBlocks| (_ bv65536 64)) (bvsge |totalBlocks| (_ bv1 64)) (bvsle |totalBlocks| (_ bv65536 64))) (not (bvsge (ite (bvslt |requestedBlocks| |totalBlocks|) |requestedBlocks| |totalBlocks|) (_ bv1 64)))))
(check-sat)
(pop)

; obligation: sparseAttentionBlockCount_ensures_2 (postcondition `result <= totalBlocks` holds on all exit paths)
(push)
(assert (and (and (bvsge |requestedBlocks| (_ bv1 64)) (bvsle |requestedBlocks| (_ bv65536 64)) (bvsge |totalBlocks| (_ bv1 64)) (bvsle |totalBlocks| (_ bv65536 64))) (not (bvsle (ite (bvslt |requestedBlocks| |totalBlocks|) |requestedBlocks| |totalBlocks|) |totalBlocks|))))
(check-sat)
(pop)

; obligation: sparseAttentionBlockCount_ensures_3 (postcondition `result <= requestedBlocks` holds on all exit paths)
(push)
(assert (and (and (bvsge |requestedBlocks| (_ bv1 64)) (bvsle |requestedBlocks| (_ bv65536 64)) (bvsge |totalBlocks| (_ bv1 64)) (bvsle |totalBlocks| (_ bv65536 64))) (not (bvsle (ite (bvslt |requestedBlocks| |totalBlocks|) |requestedBlocks| |totalBlocks|) |requestedBlocks|))))
(check-sat)
(pop)
