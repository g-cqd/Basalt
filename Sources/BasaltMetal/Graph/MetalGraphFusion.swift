import BasaltCore
import Synchronization

struct MetalGraphFusion: Sendable {
    struct Fold: Sendable, Equatable {
        enum Kind: String, Sendable, Equatable, CaseIterable {
            /// y = silu(g) · u, evaluated in the multiply's kernel instead of two.
            case gate
            /// z = W·x + r, added into the GEMV's fp32 accumulator before it is stored — the same two fp32 numbers added in the same order a separate add would use.
            case residual
            /// A residual add whose sum the next node also normalises; the sum is kept because both readers need it.
            case residualNorm
            /// y = silu(g) · (W·x) in one launch; host is the middle of four nodes, absorbing two nodes that are not adjacent to it.
            case gatedProjection
            /// A key rotation folded into the cache-append kernel that stores it; the one fold whose absorbed node runs before its host.
            case rotatedAppend
            /// A normalisation folded into each projection that reads it — replicated (recomputed per reader), never moved, since more than one reader needs it live.
            case normalisedProjection
            /// z = W·x + b, with b read exactly where `residual` reads its addend; only matches at sequence length 1, where a bias row and a residual row are the same shape.
            case biasedProjection
            /// z = W·rms(x) + b in one launch: the normalisation is replicated across sibling projections, the bias add is moved and owned by this launch alone.
            case normalisedBiasedProjection
            /// Single-dispatch decode attention: absorbs Q RoPE + K RoPE + KV append + online-softmax attention into one launch.
            case fusedDecodeAttention
            /// y = silu(Wg·x) · (Wu·x) at one position, in one dual-row GEMV: host is the up projection, absorbing the gate
            /// projection, its activation and the multiply — and the normalisation both read, replicated, when the twin folds it.
            case swiGLUProjection
            /// y = silu(gate) · rms_norm(x) in one launch (the tail of every GatedDeltaNet linear-attention block):
            /// host is the rmsNorm, absorbing the silu activation of `gate` and the multiply joining them.
            case gatedNorm
            /// y = rms_norm(x, gain) + other in one launch (Gemma 2/3/4 post-norm residuals and PLE combination):
            /// host is the rmsNorm, absorbing the add joining it with `other`.
            case postNormAdd
        }

        let kind: Kind

        let host: Int

        let absorbed: [Int]

        /// Values this launch does not write, because nothing outside the fold reads them.
        let dropped: [String]

        let replicated: Set<Int>

        init(
            kind: Kind, host: Int, absorbed: [Int], dropped: [String],
            replicated: Set<Int> = []
        ) {
            self.kind = kind
            self.host = host
            self.absorbed = absorbed
            self.dropped = dropped
            self.replicated = replicated
        }

        /// Graph order, not host-first — `rotatedAppend`'s absorbed node runs before its host, and `objections(against:readers:)` relies on this order to detect a member reading before an earlier member writes.
        var covered: [Int] {
            var ordered: [Int] = []
            ordered.reserveCapacity(absorbed.count + 1)
            var inserted = false
            for node in absorbed {
                if !inserted, host < node {
                    ordered.append(host)
                    inserted = true
                }
                ordered.append(node)
            }
            if !inserted { ordered.append(host) }
            return ordered
        }
    }

    enum Action: Sendable, Equatable {
        case emit
        case fused(Fold)
        case folded
    }

    let actions: [Action]

    /// Not an environment variable: A/B comparisons must toggle within one process run, since consecutive runs of
    /// this machine differ by more than the effect being measured. Task-local rather than a process-wide `Mutex`:
    /// a race scopes its arm to the task compiling it, so one test's arm cannot change the plan a concurrent test is
    /// compiling — which the shared value did, and which failed the fusion suite whenever the two overlapped.
    @TaskLocal static var replicatesNormalisation = true

    @TaskLocal static var foldsProjectionBias = true

    /// When enabled, single-token decode attention absorbs both Q and K RoPE nodes and the KV cache append
    /// into one `attention_fused_decode_{f16,f32}` launch (cutting 2 dispatches & 1 barrier per layer).
    @TaskLocal static var fusesDecodeAttention = true

    /// When enabled, a decode step's gate and up projections and the `silu(g) · u` joining them are one SwiGLU GEMV
    /// (cutting 2 dispatches & 1 barrier per layer) wherever the projection's packing has a SwiGLU twin.
    @TaskLocal static var fusesSwiGLUProjection = true

    /// When enabled, `silu(gate) · rms_norm(x)` folds into one `rms_norm_silu_gated` launch (cutting 1 dispatch,
    /// 1 barrier and the intermediate `delta_norm` write/read per GatedDeltaNet layer in both decode and prefill).
    @TaskLocal static var fusesGatedNorm = true

    /// When enabled, `rms_norm(x, gain) + other` folds into one `rms_norm_add` launch (Gemma 2/3/4 post-norm
    /// attention/FFN/PLE residuals and PLE token-embedding combination).
    @TaskLocal static var fusesPostNormAdd = true

    /// Skips validation — for tests exercising `objections(against:readers:)` on a plan it would reject. Production plans come from `init(of:readers:)`.
    init(actions: [Action]) { self.actions = actions }

    init(of graph: ComputeGraph, readers: MetalValueReaders, batchSequences: Int = 1) {
        var actions = [Action](repeating: .emit, count: graph.nodes.count)
        var spoken = [Bool](repeating: false, count: graph.nodes.count)
        for index in graph.nodes.indices where !spoken[index] {
            let planned = Self.folds(
                at: index, of: graph, readers: readers, spoken: spoken, batchSequences: batchSequences)
            for fold in planned {
                actions[fold.host] = .fused(fold)
                spoken[fold.host] = true
                for absorbed in fold.absorbed {
                    actions[absorbed] = .folded
                    spoken[absorbed] = true
                }
            }
        }
        self.actions = actions
    }

    private static func folds(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool],
        batchSequences: Int
    ) -> [Fold] {
        let normalised =
            replicatesNormalisation
            ? normalisedProjectionFolds(at: index, of: graph, readers: readers, spoken: spoken)
            : []
        if !normalised.isEmpty { return normalised }
        return fold(
            at: index, of: graph, readers: readers, spoken: spoken, batchSequences: batchSequences
        )
        .map { [$0] } ?? []
    }

    private static func fold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool],
        batchSequences: Int
    ) -> Fold? {
        if batchSequences == 1 {
            if fusesDecodeAttention,
                let fold = fusedDecodeAttentionFold(
                    at: index, of: graph, readers: readers, spoken: spoken)
            {
                return fold
            }
            if let fold = rotatedAppendFold(at: index, of: graph, readers: readers, spoken: spoken) {
                return fold
            }
        }
        if let fold = residualNormFold(at: index, of: graph, spoken: spoken) { return fold }
        if let fold = swiGLUProjectionFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = gatedProjectionFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = gatedNormFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = postNormAddFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = gateFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = residualFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        return biasFold(at: index, of: graph, readers: readers, spoken: spoken)
    }
}
