; id: isValidShardCount
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.isValidShardCount(_:)
; expect: sat unsat unsat
(set-logic QF_BV)
(declare-const |shardCount| (_ BitVec 64))

; obligation: isValidShardCount_non_vacuity (preconditions of `BasaltFormalContracts.isValidShardCount(_:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |shardCount| (bvneg (_ bv100 64))) (bvsle |shardCount| (_ bv1000 64))))
(check-sat)
(pop)

; obligation: isValidShardCount_ensures_1 (postcondition `implies(shardCount < 1 || shardCount > 64, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |shardCount| (bvneg (_ bv100 64))) (bvsle |shardCount| (_ bv1000 64))) (not (=> (or (bvslt |shardCount| (_ bv1 64)) (bvsgt |shardCount| (_ bv64 64))) (not (and (bvsge |shardCount| (_ bv1 64)) (bvsle |shardCount| (_ bv64 64))))))))
(check-sat)
(pop)

; obligation: isValidShardCount_ensures_2 (postcondition `implies(shardCount >= 1 && shardCount <= 64, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |shardCount| (bvneg (_ bv100 64))) (bvsle |shardCount| (_ bv1000 64))) (not (=> (and (bvsge |shardCount| (_ bv1 64)) (bvsle |shardCount| (_ bv64 64))) (and (bvsge |shardCount| (_ bv1 64)) (bvsle |shardCount| (_ bv64 64)))))))
(check-sat)
(pop)
