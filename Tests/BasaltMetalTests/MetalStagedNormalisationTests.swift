import BasaltBackends
import BasaltFormats
import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// That the staged normalising GEMVs are the ones a real checkpoint actually
/// compiles to, and that each one is handed the threadgroup memory it reads.
///
/// **This exists because the change it guards is invisible to every other
/// test.** The staged form is bit-identical to the twin it replaces — that is
/// the point of it, and ``MetalNormalisedGEMVTests`` proves it on the device —
/// so a builder that silently stopped selecting it would still produce the right
/// tokens, still pass `bench.py verify` 8/8, and cost the whole gain. The only
/// way to catch that is to look at which kernel the region chose.
///
/// The second assertion is the one with teeth. A staged kernel dispatched
/// without `setThreadgroupMemoryLength` reads a zero-length threadgroup
/// allocation, which Metal does not diagnose: the operand comes back as
/// whatever is there, and on this hardware "whatever is there" is frequently the
/// previous dispatch's staging — so the model produces fluent text from the
/// wrong activations. `.fixed(columns * 4)` on every staged step is what stops
/// that, and the check is that no staged step lacks it and no unstaged one
/// carries it.
///
/// Skipped, not failed, when the checkpoints are absent.
@Suite("Staged normalisation selection")
struct MetalStagedNormalisationTests {
    static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// The steps of a compiled decode region for `name`, or `nil` when the
    /// checkpoint is not on this machine.
    ///
    /// - Complexity: one model load and one compilation.
    private func steps(of name: String) async throws -> (
        steps: [MetalGraphStep], width: Int
    )? {
        let url = Self.models.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let backend = MetalFixtures.backend() else { return nil }

        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
        let architecture = weights.architecture
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: architecture, capacity: 128, storage: .none(.float16),
            eviction: .refuse, budgetBytes: 1 << 32)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let prepared = await model.preparingDecode(over: cache)
        guard let decoder = prepared.model.compiledDecoder,
            let region = decoder.compiled as? MetalCompiledGraph
        else { return nil }
        return (region.program.steps, architecture.embeddingDimension)
    }

    /// The kernel a step selects, for the fixed-kernel steps a GEMV is one of.
    private func kernel(of step: MetalGraphStep) -> MetalKernel? {
        if case .fixed(let named) = step.kernel { return named }
        return nil
    }

    /// Which checkpoints in the benchmark set actually reach a staged GEMV, and
    /// which reach none — stated per file, because the answer is surprising and
    /// the surprise is the point.
    ///
    /// **Three of the eight stage anything at all, and the reason is the block
    /// size rather than the rule.** A K-quant super-block is 256 weights, so a
    /// tensor whose reduction length is not a multiple of 256 cannot be one.
    /// SmolLM2's embedding is 576 wide and 576 is not — so in *every* SmolLM2
    /// file the q, k, v, gate, up and head tensors, which are the ones that
    /// normalise, fall back to a 32-block packing, and the only tensor that can
    /// be Q4_K or Q6_K is the down projection at 1536 wide, which consumes a
    /// gated activation and normalises nothing. A file called "Q6_K" therefore
    /// has no normalising Q6_K GEMV in it.
    ///
    /// Add Q8_0 having no staged form, and what is left is: the Q4_0 file, and
    /// the two K-quant files whose 576-wide tensors fall back to Q4_0/Q5_0.
    /// Qwen2.5 and Qwen3 are Q8_0 throughout and reach none.
    ///
    /// The expectation is written as the flag rather than derived, so that a
    /// checkpoint quietly changing which packing its projections use — or the
    /// rule quietly changing which packings it admits — fails here instead of
    /// silently costing the gain.
    @Test(
        arguments: [
            ("SmolLM2-135M-Instruct-Q4_0.gguf", true),
            ("SmolLM2-135M-Instruct-Q4_K_M.gguf", true),
            ("SmolLM2-135M-Instruct-Q5_K_M.gguf", true),
            ("SmolLM2-135M-Instruct-Q6_K.gguf", false),
            ("SmolLM2-135M-Instruct-Q8_0.gguf", false),
            ("qwen2.5-0.5b-instruct-q8_0.gguf", false),
            ("Qwen3-0.6B-Q8_0.gguf", false),
        ])
    func `a real checkpoint compiles its normalising GEMVs to the staged form`(
        name: String, expected: Bool
    ) async throws {
        guard let (steps, width) = try await steps(of: name) else { return }
        let limit = MetalKernel.stagedNormalisingByteLimit
        guard width * MemoryLayout<Float>.stride <= limit else { return }

        let kernels = steps.compactMap(kernel(of:))
        let staged = kernels.filter(\.stagesItsActivation)
        // A twin left behind that *has* a staged form would mean the builder saw
        // one and declined it — the rule failing open, which costs the gain and
        // changes no output.
        let unstagedWithAForm = kernels.filter {
            $0.normalisesItsActivation && !$0.stagesItsActivation
                && $0.stagedNormalising != nil
        }
        #expect(
            !staged.isEmpty == expected,
            "\(name) compiled \(staged.count) staged GEMVs at \(width) columns")
        #expect(
            unstagedWithAForm.isEmpty,
            "\(name) kept \(unstagedWithAForm.count) normalising GEMVs that have a staged form")
    }

    /// Every staged step asks for exactly its operand row, and no other step
    /// asks for any.
    ///
    /// The length is checked against the *architecture's* width rather than
    /// against whatever the step happens to carry, because the failure being
    /// guarded is a length computed from the wrong dimension — the output width
    /// instead of the reduction length — which is right for a square projection
    /// and wrong for every other one.
    @Test(
        arguments: ["SmolLM2-135M-Instruct-Q4_0.gguf", "SmolLM2-135M-Instruct-Q5_K_M.gguf"])
    func `every staged step is handed its own row of threadgroup memory`(
        name: String
    ) async throws {
        guard let (steps, width) = try await steps(of: name) else { return }
        guard width * MemoryLayout<Float>.stride <= MetalKernel.stagedNormalisingByteLimit
        else { return }

        var checked = 0
        for step in steps {
            guard let named = kernel(of: step) else { continue }
            if named.stagesItsActivation {
                #expect(
                    step.scratch == .fixed(width * MemoryLayout<Float>.stride),
                    "\(named.rawValue) asks for \(step.scratch), not \(width) floats")
                checked += 1
            } else if case .fixed = step.scratch {
                Issue.record(
                    "\(named.rawValue) carries a fixed scratch length but stages nothing")
            }
        }
        #expect(checked > 0, "\(name) had no staged step to check")
    }
}
