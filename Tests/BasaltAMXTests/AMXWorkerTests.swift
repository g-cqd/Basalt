import BasaltCore
import Foundation
import Testing

@testable import BasaltAMX

/// The threading rule, exercised rather than asserted.
///
/// The coprocessor's enable bit is per thread, and the kernel takes it and
/// releases it inside one synchronous call — so the thing that has to be true is
/// that the call is synchronous and on a thread that will not move under it. A
/// Swift `async` function cannot promise either. ``AMXWorker`` closes that by
/// construction, twice over: the kernel is a method on ``AMXThreadToken``, whose
/// initialiser is `fileprivate` to the worker's own file and is called in exactly
/// one place — the body of a dedicated non-cooperative `Thread` — and the C entry
/// point is imported in one file that has no other reason to exist, so Swift's
/// file-scoped imports keep the rest of the module from naming it. There is no
/// expression that calls the kernel from anywhere else, so the failure this suite
/// would otherwise be testing for cannot be written.
///
/// What is left to test is that the structure *behaves*: that concurrent callers
/// from the cooperative pool all get right answers, that they get them from one
/// worker, and that the weight packing they share is shared rather than repeated.
@Suite("AMX worker")
struct AMXWorkerTests {
    /// Sixteen tasks on the cooperative pool, every one of them correct.
    ///
    /// This is the arrangement that would SIGILL if the kernel ran on the calling
    /// thread — sixteen pool threads, none of which has an enable bit, with
    /// suspension points between them. It is also the arrangement that measured
    /// 0.42x aggregate throughput when eight threads really did contend for the
    /// block. Both are handled by the same thing: the work goes to one worker.
    @Test
    func `concurrent callers from the cooperative pool all get right answers`() async throws {
        guard AMXFixtures.backend() != nil else { return }
        let errors = await withTaskGroup(of: Double?.self) { group in
            for index in 0 ..< 16 {
                group.addTask {
                    try? AMXFixtures.disagreement(
                        rows: 4 + index, columns: 32 + index, inner: 64)
                }
            }
            var seen: [Double] = []
            for await error in group { if let error { seen.append(error) } }
            return seen
        }
        #expect(errors.count == 16, "a concurrent caller failed outright")
        for error in errors {
            #expect(error < AMXFixtures.tolerance, "backward error \(error) under contention")
        }
    }

    /// The same weight tensor is gathered into panels once, not once per call.
    ///
    /// Packing is O(*n* · *k*) and the whole reason the split entry point exists.
    /// A cache that missed every time would still be correct and would give back
    /// the entire benefit, silently — which is why residency is asserted rather
    /// than inferred from a timing.
    @Test func `a weight tensor is packed once and reused across calls`() throws {
        guard let backend = AMXFixtures.backend() else { return }
        backend.packed.removeAll()
        #expect(backend.packed.residentBytes == 0)

        let input = try AMXFixtures.tensor(rows: 8, columns: 128, seed: 1, name: "x")
        let weights = try AMXFixtures.tensor(rows: 64, columns: 128, seed: 5, name: "w")
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)

        try backend.matrixMultiply(request, into: &output)
        let afterFirst = backend.packed.residentBytes
        #expect(afterFirst > 0, "nothing was packed")

        for _ in 0 ..< 8 { try backend.matrixMultiply(request, into: &output) }
        #expect(
            backend.packed.residentBytes == afterFirst,
            "the same weights were packed again")
    }

    /// A budget of zero packs, uses and drops rather than refusing.
    ///
    /// The eviction loop runs after insertion, so a single matrix larger than the
    /// whole budget is still served — the caller's own reference keeps the panels
    /// alive for the call they were made for. A cache that refused instead would
    /// turn a memory *policy* into a correctness failure.
    @Test func `a tensor larger than the whole budget is served and then dropped`() throws {
        guard AMXFixtures.backend() != nil else { return }
        let cache = PackedWeightCache(budgetBytes: 0)
        let weights = try AMXFixtures.tensor(rows: 64, columns: 128, seed: 5, name: "w")
        let panels = try cache.panels(for: weights, columns: 64, inner: 128)
        #expect(panels.byteCount > 0)
        #expect(cache.residentBytes == 0, "an over-budget entry was retained")
    }

    /// Two views of the same bytes at the same shape share one packing.
    ///
    /// The key is an address and a shape rather than a tensor name, because this
    /// layer never sees a name and two windows onto the same weights are the same
    /// matrix whatever the loader called them.
    @Test func `two views of the same bytes share one packing`() throws {
        guard AMXFixtures.backend() != nil else { return }
        let cache = PackedWeightCache(budgetBytes: 64 * 1024 * 1024)
        let weights = try AMXFixtures.tensor(rows: 64, columns: 128, seed: 5, name: "w")
        let renamed = try TensorView(
            descriptor: try TensorDescriptor(
                name: "a different name", shape: weights.shape,
                quantisation: weights.quantisation, dataOffset: 0),
            bytes: weights.bytes)
        _ = try cache.panels(for: weights, columns: 64, inner: 128)
        let after = cache.residentBytes
        _ = try cache.panels(for: renamed, columns: 64, inner: 128)
        #expect(cache.residentBytes == after)
    }
}
