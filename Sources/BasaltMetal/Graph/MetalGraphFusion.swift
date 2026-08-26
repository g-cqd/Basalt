import BasaltCore
import Synchronization

/// Which nodes this backend can emit as one kernel launch instead of several.
///
/// **A launch is the unit being saved, not arithmetic.** The folds here are all
/// trivial arithmetic: a residual add is one pass over `embeddingDimension`
/// floats and a gate multiply one pass over `feedForwardDimension`, against
/// projections of `n · k`. What they cost is a *dispatch* — a pipeline switch,
/// three `setBuffer`s, a constant and a `dispatchThreadgroups`, measured at
/// ~3.1 µs of host encode each — and, once a value stops being materialised, a
/// pass over it in both directions.
///
/// **No fold here changes a bit of the result**, and that is the property that
/// makes them safe to take without a numerical argument. Each case says why
/// below.
///
/// ### What this file became, and why it had to
///
/// It used to pair `nodes[i]` with `nodes[i+1]` and nothing else, and — except
/// ``Fold/Kind/residualNorm`` — required the value between them to have exactly
/// one reader. That expressed the two folds it shipped with and could not
/// express any of the ones that were left, which are *n-ary*, *non-adjacent*, or
/// both: a gated feed-forward's activation and multiply belong to the **up**
/// projection, which is three nodes and two other values away from the multiply
/// that ends it.
///
/// So a plan is no longer an action per node. It is a set of ``Fold``s, each
/// naming a **host** — the node that keeps its launch — an arbitrary set of
/// **absorbed** nodes that launch computes as well, and the values that launch
/// therefore no longer writes. Adjacency is not a rule any more; the rules are
/// stated as ``Objection``s and checked, which is what makes the generality
/// safe rather than merely available. See ``objections(against:readers:)``.
///
/// **A bias add is folded, and the argument that said it should not be was
/// about the wrong width.** It used to be declined here on the grounds that its
/// right operand is a compiled-in constant rather than a value the region
/// computed, and that a broadcast row would make every packing's hot loop carry
/// a second addressing mode. Neither survives at one position. A bias is one
/// float per output row; a residual buffer is one float per output row; at one
/// position those are the same thing, and `add_residual` is already the
/// addressing mode. So ``Fold/Kind/biasedProjection`` reads the bias where a
/// residual would have been read, and the hot loop is not touched at all. Above
/// one position the broadcast is real and the fold is declined, exactly as
/// ``Fold/Kind/residual`` is.
struct MetalGraphFusion: Sendable {
    /// One launch that computes more than one node.
    struct Fold: Sendable, Equatable {
        /// What the host kernel is being asked to do with what it absorbed.
        ///
        /// The emitter switches on this, so it names a *shape* rather than a
        /// node list: two folds of the same kind differ only in which nodes they
        /// name.
        enum Kind: String, Sendable, Equatable, CaseIterable {
            /// An activation whose product with another value the same launch
            /// computes. `a = silu(g)` then `y = a · u` becomes `y = silu(g) · u`,
            /// evaluated by the same expression in the same kernel.
            case gate
            /// A projection that adds the residual the node after it adds.
            /// `y = W · x` then `z = r + y` becomes `z = W · x + r`. The GEMV
            /// already reduces in fp32 and already writes one float per row; the
            /// fold adds `r[row]` to that float before storing it, which is the
            /// same two fp32 numbers added in the same order.
            case residual
            /// A residual add whose sum the next node normalises, producing both
            /// the sum and the normalised row.
            ///
            /// The one fold whose intermediate survives, and the reason
            /// ``Fold/dropped`` is a list rather than "the host's output". A
            /// block's residual stream has two readers — the normalisation in
            /// front of the next sub-block and the addition at the end of it — so
            /// the value between the pair is one the region genuinely needs. The
            /// kernel writes it. What is removed is the launch and two of the
            /// five passes over the row, not a value.
            case residualNorm
            /// A projection whose product is gated by an activation of a value
            /// computed earlier: `u = W · x`, `a = silu(g)`, `y = a · u` becomes
            /// one launch writing `y = silu(g) · (W · x)`.
            ///
            /// **The fold this file was rebuilt for.** Its host is the *middle*
            /// node of four, it absorbs two nodes that are not adjacent to it,
            /// and the activation it absorbs reads a value the fold does not
            /// contain. None of that is expressible as a pair.
            ///
            /// Exact for the same reason ``residual`` is: the accumulator is
            /// already fp32 and `u` was already stored from it without rounding,
            /// so `silu(g) · acc` is `silu(g) · u` evaluated on the same bits.
            case gatedProjection
            /// A key rotation computed by the cache append that stores it.
            ///
            /// **The first fold whose absorbed node runs *before* its host**, and
            /// the reason ``Fold/covered`` is ascending rather than host-first.
            /// An attention node lowers to three dispatches, the first of which
            /// writes this step's keys into the ring; the rotation in front of it
            /// exists only to produce what that dispatch stores. So the host is
            /// the attention node, it absorbs a node two positions *earlier*, and
            /// the kernel evaluates what it absorbed first.
            ///
            /// **It is the rope fold that pays, and that is a measurement rather
            /// than a preference.** A block's two rotations are independent and
            /// are therefore co-dispatched. Folding the *query* rotation into the
            /// reduction leaves the key rotation standing alone in the group they
            /// shared: one launch fewer and the same number of barriers. Folding
            /// the key rotation into the append empties that group — what is left
            /// of it joins the append — and a decode step falls from eleven
            /// groups a block to ten. Measured on the census: query-into-reduction
            /// alone is 422 launches in 332 groups against a baseline of 452 in
            /// 332, and key-into-append alone is 422 in **302**.
            ///
            /// **Exact.** `Rotary.h` holds one copy of the pairing and the
            /// rotation, which `rope_apply` and the append both evaluate, so the
            /// folded form is not a second spelling of the same formula that fast
            /// math is free to contract differently.
            case rotatedAppend
            /// A projection that evaluates the normalisation of its own operand.
            ///
            /// **The first fold whose absorbed node is computed by more than one
            /// launch**, and the reason ``replicates`` exists. Every other fold
            /// here *moves* work: exactly one launch ends up doing it, and the
            /// value between them stops being written. A normalisation is read
            /// by two or three projections at once, so moving it into one of
            /// them leaves the other two reading what that one wrote — which is
            /// a read against a write, and therefore still a barrier.
            ///
            /// So this one *copies* it. All three projections reduce the same
            /// row, none of them writes anything another reads, and the group
            /// boundary in front of them disappears. What it costs is the
            /// reduction done three times over — 256 lanes over
            /// `embeddingDimension` against the projection's own `n · k` — and
            /// twelve kernels instead of one.
            ///
            /// **Both halves of that are measurements.** The shared spelling was
            /// priced at 361 launches in **301** groups and this one at 361 in
            /// **241**, against an indirect command buffer's break-even near 254;
            /// see ``MetalFoldPricingTests``. And the fold is worth 61 of each
            /// because a decode step's normalisations are all plain `rms_norm` —
            /// the residual in front of them folds *backwards* into the
            /// projection that produced it, so ``residualNorm`` never matches at
            /// one position.
            ///
            /// **Exact.** Not by argument but by construction: `Normalisation.h`
            /// holds one copy of the reduction and of the pointwise application,
            /// with the association pinned against fast math, and `rms_norm` and
            /// all twelve twins call it. ``MetalNormalisedGEMVTests`` checks each
            /// twin against `rms_norm` followed by its plain form on the device,
            /// bit for bit.
            case normalisedProjection
            /// A projection that adds its own compiled-in bias row.
            /// `y = W · x` then `z = y + b` becomes `z = W · x + b`, with `b`
            /// read exactly where ``residual`` reads its addend.
            ///
            /// **The three of these in a block are one whole level of it**, and
            /// that is the only reason this exists. A Qwen2.5 block's query, key
            /// and value projections are mutually independent and share a group;
            /// the three bias adds that read them are mutually independent and
            /// share the *next* one. Measured on `mlx-qwen`, that second group is
            /// 24 of the region's 266 and costs a barrier apiece to move about
            /// ten kilobytes.
            ///
            /// **Only at one position, and the constraint is the broadcast
            /// rather than the kernel.** A bias is `n` values against an
            /// `n × tokens` product, so above one position the add is a genuine
            /// broadcast and the GEMV's `residual[row]` would be the wrong
            /// address. At one position the two extents coincide, and the
            /// degeneracy is checked rather than assumed — see
            /// ``MetalGraphFusion/biasAdd(after:of:readers:spoken:)``.
            ///
            /// **Exact**, for the reason ``residual`` is: the accumulator is
            /// already fp32 and the product was already stored from it without
            /// rounding, so `total + b[row]` adds the same two fp32 numbers the
            /// elementwise kernel added, in the same order.
            case biasedProjection
            /// A projection that evaluates the normalisation of its own operand
            /// *and* adds its own bias row: one launch for `z = W · rms(x) + b`.
            ///
            /// **The first fold whose absorbed nodes are not the same kind of
            /// claim**, and the reason ``Fold/replicated`` is a set rather than a
            /// flag. The normalisation is *recomputed* here — two or three
            /// projections each evaluate it and none of them owns it — while the
            /// bias add is *moved*, and exactly one launch may claim it. A
            /// relaxation keyed on the fold rather than on the node would have
            /// let a second launch claim the same bias without objection.
            ///
            /// Planned only where both halves would have been taken on their
            /// own, so it inherits ``MetalKernel/normalisingFoldPays``: on the
            /// eight packings where a normalising twin's prologue costs more than
            /// the launch it saves, the projection takes ``biasedProjection`` and
            /// the normalisation keeps its own dispatch.
            case normalisedBiasedProjection
        }

        let kind: Kind

        /// The node whose launch survives, and at whose position in the graph
        /// the whole fold is emitted.
        let host: Int

        /// Nodes that launch also computes, ascending, never containing
        /// ``host``.
        let absorbed: [Int]

        /// Values the launch does not write.
        ///
        /// Stated rather than derived, because the two are genuinely different
        /// questions: ``residualNorm`` absorbs a node and drops nothing, while
        /// ``gatedProjection`` drops the *host's* own output as well as an
        /// absorbed node's. Every one of these is checked to have no reader
        /// outside the fold before the plan is accepted.
        let dropped: [String]

        /// Which of ``absorbed`` this launch computes *alongside* other launches
        /// computing the same node, rather than claiming.
        ///
        /// **What "absorbed" means, split in two.** By default it means "moved
        /// here": exactly one launch computes the node and
        /// ``Objection/absorbedTwice(node:by:and:)`` is what enforces that. A
        /// node named here means "computed here as well", so several folds may
        /// name it and the objection is relaxed for it — and only for it,
        /// because two *non*-replicating claims on one node is still a launch
        /// computing something another launch also computes, at a different
        /// destination.
        ///
        /// It also changes what "dropped" has to prove. A value is dropped when
        /// nothing outside the fold reads it, and for a replicated node the fold
        /// is not one launch but all the launches that share it — so
        /// ``drops(of:in:readers:replicatedBy:)`` tests the union.
        ///
        /// **A set rather than a flag on the fold, and the difference is a
        /// live one.** ``Kind/normalisedBiasedProjection`` absorbs two nodes and
        /// replicates one of them: the normalisation is shared with its sibling
        /// projections, the bias add belongs to this launch alone. A relaxation
        /// keyed on the fold would have extended to the bias, and two launches
        /// each adding the same bias to different destinations is a plan where
        /// one of them is writing a value nothing should read.
        ///
        /// Empty by default, which is the safe direction: a recogniser that
        /// forgets to name a genuinely shared node is refused at build by
        /// ``Objection/absorbedTwice(node:by:and:)`` rather than emitted.
        let replicated: Set<Int>

        /// - Complexity: O(*replicated*).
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

        /// Every node this launch covers, in the order the kernel evaluates
        /// them — which is **graph order**, not the host first.
        ///
        /// It was host-first while every fold was an epilogue: the host computed
        /// its own product and then whatever read it, so the two orders agreed.
        /// ``Kind/rotatedAppend`` absorbs a node that stands *earlier* than its
        /// host and whose output the host consumes, and there the two orders
        /// disagree — the kernel has to rotate before it stores. Graph order is
        /// the one that is right for both, and it is what makes
        /// ``objections(against:readers:)`` mean what it says: walking `covered`
        /// and remembering what has been written is a check that no member reads
        /// something no earlier member has produced.
        ///
        /// - Complexity: O(*absorbed*) — `absorbed` is ascending, so this is one
        ///   merge rather than a sort.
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

    /// What to do with the node at each index.
    enum Action: Sendable, Equatable {
        /// Emit it on its own.
        case emit
        /// Emit it as the host of this fold.
        case fused(Fold)
        /// Already emitted, inside an earlier node's launch.
        case folded
    }

    /// One action per node, in the graph's own order.
    let actions: [Action]

    /// Whether ``Fold/Kind/normalisedProjection`` is planned at all.
    ///
    /// **The one fold here that is not free, and the only way to find that out
    /// is to build both regions and alternate them.** Every other fold removes a
    /// launch and changes nothing about the launches that remain. This one
    /// changes the *kernel*: five of a block's seven projections become their
    /// normalising twin, and a twin has to read the whole activation row and
    /// reduce it before its first weight load can issue. `GPURoof`'s `norm` mode
    /// prices that at 1.28–1.58× on the kernel alone, against two dispatches and
    /// two barriers a block saved — which are quantities in different units, so
    /// neither number decides it.
    ///
    /// A `Mutex` rather than an environment variable because the comparison has
    /// to happen in one window: two consecutive runs of this machine differ by
    /// more than the effect. See
    /// ``MetalCompiledGraph/race(_:passes:warm:)``.
    static let replicatesNormalisation = Mutex(true)

    /// Whether ``Fold/Kind/biasedProjection`` and its normalising form are
    /// planned at all.
    ///
    /// **The baseline this fold was priced against, and it is the old kernel
    /// rather than a null setting of a new one.** Both arms compile the same
    /// twelve GEMV pipelines out of the same library and dispatch them at the
    /// same grids; what differs is whether three of a block's launches exist.
    /// So this switches a *plan*, and every kernel it reaches is one that was
    /// already shipping — which is what stops the comparison measuring an
    /// unrolled loop that grew a runtime exit.
    ///
    /// A `Mutex` for the reason ``replicatesNormalisation`` is one: two
    /// consecutive runs of this machine differ by more than the effect, so the
    /// two regions have to be built in one process and submitted alternately.
    static let foldsProjectionBias = Mutex(true)

    /// Takes a plan as given, without checking it.
    ///
    /// The initialiser a test uses to hand this type a plan it would never
    /// build, so that ``objections(against:readers:)`` can be shown to reject
    /// it. Production plans come from ``init(of:readers:)``, which builds and
    /// then checks.
    ///
    /// - Complexity: O(1).
    init(actions: [Action]) { self.actions = actions }

    /// Plans `graph`.
    ///
    /// The rules are tried in a fixed order at each node and the first that
    /// matches wins, which is what keeps the plan a function of the graph rather
    /// than of the order the recognisers happen to be written in. A node already
    /// spoken for — as a host or as something absorbed — is skipped.
    ///
    /// **A recogniser decides a set of launches, not one.** It returned a single
    /// fold while every rule named one host; ``Fold/Kind/normalisedProjection``
    /// names one *absorbed* node and every launch that reads it, and it has to
    /// be all of them or none — a normalisation with one reader left over is a
    /// normalisation that still has to be written, and then the launch it would
    /// have saved is still there. So the whole set is planned at the absorbed
    /// node's own index, in one step, and the walk skips its hosts afterwards.
    ///
    /// - Complexity: O(*nodes* · *operands*).
    init(of graph: ComputeGraph, readers: MetalValueReaders) {
        var actions = [Action](repeating: .emit, count: graph.nodes.count)
        var spoken = [Bool](repeating: false, count: graph.nodes.count)
        for index in graph.nodes.indices where !spoken[index] {
            let planned = Self.folds(at: index, of: graph, readers: readers, spoken: spoken)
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

    /// The launches the first matching rule at `index` wants, or none.
    ///
    /// - Complexity: O(*operands* · *readers*).
    private static func folds(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> [Fold] {
        // First, and it collides with nothing below: it is keyed on a
        // normalisation, and every rule after it hosts an attention node, an
        // add, an activation or a projection. It is also the only one planned
        // from the absorbed node rather than from a host, so reaching it first
        // is what lets the projections it claims still be unspoken.
        let normalised =
            replicatesNormalisation.withLock { $0 }
            ? normalisedProjectionFolds(at: index, of: graph, readers: readers, spoken: spoken)
            : []
        if !normalised.isEmpty { return normalised }
        return fold(at: index, of: graph, readers: readers, spoken: spoken).map { [$0] } ?? []
    }

    /// The first single-host fold that fits at `index`, or `nil`.
    ///
    /// - Complexity: O(*operands*).
    private static func fold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        // First, and it cannot collide with any of the others: its host is an
        // attention node, and every rule below hosts an add, an activation or a
        // projection. Checked here rather than last only so that the one fold
        // that reaches backwards is read before the ones that do not.
        if let fold = rotatedAppendFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        // Checked before the single-reader folds below, because it is the one
        // that does not need the rule: this pair's intermediate is stored, so a
        // second reader is served exactly as it was.
        if let fold = residualNormFold(at: index, of: graph, spoken: spoken) { return fold }
        // Before `gate`, which matches the same multiply and covers strictly
        // less: this one removes the up projection's *output* as well as the
        // multiply's launch. Where its extra conditions do not hold — a decode
        // step's, most of all, where the two projections it serialises were
        // running side by side — `gate` still does.
        if let fold = gatedProjectionFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = gateFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        if let fold = residualFold(at: index, of: graph, readers: readers, spoken: spoken) {
            return fold
        }
        // Last, and it cannot collide with the one above it: both host a
        // projection whose next node adds something to its product, and they
        // are told apart by whether that something is a constant. Reached only
        // where ``normalisedProjectionFolds(at:of:readers:spoken:)`` declined —
        // on a packing whose normalising twin does not pay, or a projection
        // whose operand is not a normalisation at all.
        return biasFold(at: index, of: graph, readers: readers, spoken: spoken)
    }
}
