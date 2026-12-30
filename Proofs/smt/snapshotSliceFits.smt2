; id: snapshotSliceFits
; claim: formal contract and trap-freedom proof for BasaltFormalContracts.snapshotSliceFits(offset:count:bufferLength:)
; expect: sat unsat unsat unsat unsat unsat
(set-logic QF_BV)
(declare-const |offset| (_ BitVec 64))
(declare-const |count| (_ BitVec 64))
(declare-const |bufferLength| (_ BitVec 64))

; obligation: snapshotSliceFits_non_vacuity (preconditions of `BasaltFormalContracts.snapshotSliceFits(offset:count:bufferLength:)` are satisfiable (non-vacuous))
(push)
(assert (and (bvsge |offset| (bvneg (_ bv1 64))) (bvsle |offset| (_ bv1073741824 64)) (bvsge |count| (bvneg (_ bv1 64))) (bvsle |count| (_ bv1073741824 64)) (bvsge |bufferLength| (_ bv0 64)) (bvsle |bufferLength| (_ bv1073741824 64))))
(check-sat)
(pop)

; obligation: snapshotSliceFits_trap-freedom_1 (checked `+` does not overflow)
(push)
(assert (and (and (and (bvsge |offset| (bvneg (_ bv1 64))) (bvsle |offset| (_ bv1073741824 64)) (bvsge |count| (bvneg (_ bv1 64))) (bvsle |count| (_ bv1073741824 64)) (bvsge |bufferLength| (_ bv0 64)) (bvsle |bufferLength| (_ bv1073741824 64))) (and (bvsge |offset| (_ bv0 64)) (bvsge |count| (_ bv0 64)))) (not (= (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |count|)) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |count|))))))))
(check-sat)
(pop)

; obligation: snapshotSliceFits_ensures_1 (postcondition `implies(offset < 0 || count < 0 || offset + count > bufferLength, !result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |offset| (bvneg (_ bv1 64))) (bvsle |offset| (_ bv1073741824 64)) (bvsge |count| (bvneg (_ bv1 64))) (bvsle |count| (_ bv1073741824 64)) (bvsge |bufferLength| (_ bv0 64)) (bvsle |bufferLength| (_ bv1073741824 64))) (not (=> (or (or (bvslt |offset| (_ bv0 64)) (bvslt |count| (_ bv0 64))) (bvsgt (bvadd |offset| |count|) |bufferLength|)) (not (and (and (bvsge |offset| (_ bv0 64)) (bvsge |count| (_ bv0 64))) (bvsle (bvadd |offset| |count|) |bufferLength|)))))))
(check-sat)
(pop)

; obligation: snapshotSliceFits_ensures_2 (postcondition `implies(offset >= 0 && count >= 0 && offset + count <= bufferLength, result)` holds on all exit paths)
(push)
(assert (and (and (bvsge |offset| (bvneg (_ bv1 64))) (bvsle |offset| (_ bv1073741824 64)) (bvsge |count| (bvneg (_ bv1 64))) (bvsle |count| (_ bv1073741824 64)) (bvsge |bufferLength| (_ bv0 64)) (bvsle |bufferLength| (_ bv1073741824 64))) (not (=> (and (and (bvsge |offset| (_ bv0 64)) (bvsge |count| (_ bv0 64))) (bvsle (bvadd |offset| |count|) |bufferLength|)) (and (and (bvsge |offset| (_ bv0 64)) (bvsge |count| (_ bv0 64))) (bvsle (bvadd |offset| |count|) |bufferLength|))))))
(check-sat)
(pop)

; obligation: snapshotSliceFits_trap-freedom_2 (checked `+` does not overflow)
(push)
(assert (and (and (and (bvsge |offset| (bvneg (_ bv1 64))) (bvsle |offset| (_ bv1073741824 64)) (bvsge |count| (bvneg (_ bv1 64))) (bvsle |count| (_ bv1073741824 64)) (bvsge |bufferLength| (_ bv0 64)) (bvsle |bufferLength| (_ bv1073741824 64))) (not (or (bvslt |offset| (_ bv0 64)) (bvslt |count| (_ bv0 64))))) (not (= (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |count|)) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |count|))))))))
(check-sat)
(pop)

; obligation: snapshotSliceFits_trap-freedom_3 (checked `+` does not overflow)
(push)
(assert (and (and (and (bvsge |offset| (bvneg (_ bv1 64))) (bvsle |offset| (_ bv1073741824 64)) (bvsge |count| (bvneg (_ bv1 64))) (bvsle |count| (_ bv1073741824 64)) (bvsge |bufferLength| (_ bv0 64)) (bvsle |bufferLength| (_ bv1073741824 64))) (and (bvsge |offset| (_ bv0 64)) (bvsge |count| (_ bv0 64)))) (not (= (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |count|)) ((_ sign_extend 1) ((_ extract 63 0) (bvadd ((_ sign_extend 1) |offset|) ((_ sign_extend 1) |count|))))))))
(check-sat)
(pop)
