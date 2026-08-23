import Testing

@testable import BasaltCore

/// Decode runs at 96-104% of the memory roof, so the bytes term of the cost
/// model *is* the prediction. A checkpoint that activates a fraction of itself
/// per token — a mixture of experts, or a nested model such as the Gemma "E4B"
/// shape at roughly 4B active of 12B stored — moves proportionally fewer bytes,
/// and a dispatcher that assumes dense residency is wrong by exactly that
/// factor.
@Suite("Sparse activation")
struct SparseActivationTests {
    @Test func `an operation that reads a third of its weights is priced at a third`() throws {
        let dense = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 4096, inner: 4096,
            activationType: .float16, weightQuantisation: .none(.float16))
        let sparse = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 4096, inner: 4096,
            activationType: .float16, weightQuantisation: .none(.float16),
            activeWeightElements: 4096 * 4096 / 3)

        let profile = try #require(CalibrationProfile.appleM1["cpu.amx"])
        let denseSeconds = try #require(profile.estimatedSeconds(for: dense))
        let sparseSeconds = try #require(profile.estimatedSeconds(for: sparse))
        // Not exactly 3x: the activations are read whole either way. That is
        // the point of computing it rather than scaling the answer.
        #expect(sparseSeconds < denseSeconds / 2.9)
        #expect(sparseSeconds > denseSeconds / 3.1)
    }

    @Test func `sparse activation cuts the arithmetic as well as the bytes`() {
        // An expert that does not fire is neither read nor multiplied, so a
        // model that only reduced the bytes term would misprice prefill.
        let sparse = OperationDescriptor(
            kind: .gemm, rows: 512, columns: 4096, inner: 4096,
            activationType: .float16, activeWeightElements: 4096 * 4096 / 4)
        let dense = OperationDescriptor(
            kind: .gemm, rows: 512, columns: 4096, inner: 4096, activationType: .float16)
        #expect(sparse.flopCount == dense.flopCount / 4)
    }

    @Test func `a dense descriptor is unchanged, so nothing already written moves`() {
        let descriptor = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 4096, inner: 4096, activationType: .float16)
        #expect(descriptor.activeWeightElements == nil)
        #expect(descriptor.effectiveWeightElements == 4096 * 4096)
        #expect(descriptor.flopCount == 2 * 4096 * 4096)
    }

    @Test func `a mixture of experts derives its active fraction from the router`() {
        // A router firing 2 of 8 experts reads a quarter of the feed-forward
        // weights, and the feed-forward is where most of a decoder's
        // parameters live.
        let sparsity = SparseActivation(expertCount: 8, activeExpertCount: 2)
        #expect(sparsity.activeParameterFraction == 0.25)
        #expect(sparsity.isSparse)
    }

    @Test func `a stated fraction wins over one derived from expert counts`() {
        // A nested model states its own ratio and has no experts at all; a
        // model that is both must be able to say so without the derivation
        // overriding it.
        let sparsity = SparseActivation(
            expertCount: 8, activeExpertCount: 2, activeParameterFraction: 4.0 / 12.0)
        #expect(sparsity.activeParameterFraction == 4.0 / 12.0)
    }

    @Test func `saying nothing is not the same as saying dense`() {
        // The distinction the format layer has to preserve: GGUF has no
        // vocabulary for nested models, so a conversion of one looks dense.
        // `nil` records that the file did not say, which is what stops a
        // runtime from treating the silence as a measurement.
        let silent = SparseActivation()
        #expect(silent.activeParameterFraction == nil)
        #expect(!silent.isSparse)
    }

    @Test func `the descriptor prints its active subset, so a plan is legible`() {
        let sparse = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 8, inner: 8, activeWeightElements: 16)
        #expect(sparse.description.contains("active=16"))
        let dense = OperationDescriptor(kind: .gemv, rows: 1, columns: 8, inner: 8)
        #expect(!dense.description.contains("active"))
    }
}
