import BasaltCore
import Testing

@testable import BasaltFormats

/// The five tables in ``GGUFFamily``, checked as tables rather than as samples.
///
/// **Why this suite is separate from `RotaryPairingTests`.** That one pins the
/// two rotary lists in full and checks the activation of nineteen named
/// families. Nineteen is a sample, and the activation table has sixteen entries
/// in one set and four in another — so four of the sixteen were unasserted, and
/// a name dropped out of `tanhGeluFamilies` would take its family from
/// `ggml_gelu` to SiLU with nothing failing. That is the *same shape* of bug the
/// rotary list already produced once: a fall-through default, reached by a name
/// nobody enumerated.
///
/// **What is checked here is structural, not transcribed.** Re-typing
/// llama.cpp's lists into a test would only assert that a set literal is
/// itself. What these check instead are the invariants the tables must satisfy
/// to be *usable*, each of which has already been violated in this file's
/// history:
///
/// - an activation entry for a family no rotation reaches advertises support
///   that can never be exercised — `openai-moe` "sat in the rotary list for the
///   life of the project under a name no converter writes";
/// - a family in two rotation lists resolves to whichever is tested first;
/// - a family in both activation sets is refused, silently ignoring the entry
///   that says which non-linearity it runs;
/// - a count that drifts is a name silently added or dropped.
@Suite("Family table completeness")
struct FamilyTableCompletenessTests {
    /// Every `general.architecture` string any of the five tables names.
    static var allNamedFamilies: Set<String> {
        GGUFFamily.interleavedFamilies
            .union(GGUFFamily.halvedFamilies)
            .union(GGUFFamily.sectionedFamilies)
            .union(GGUFFamily.textOnlySectionedFamilies)
            .union(GGUFFamily.unrotatedFamilies)
            .union(GGUFFamily.sectionBranchingFamilies.keys)
    }

    /// Families whose rotation is decided, so an activation lookup is reached.
    static var rotatableFamilies: Set<String> {
        GGUFFamily.interleavedFamilies
            .union(GGUFFamily.halvedFamilies)
            .union(GGUFFamily.sectionBranchingFamilies.keys)
    }

    /// What the loader concludes for `family`: the pairing it chose, or the
    /// feature it refused under.
    private func outcome(of family: String) -> String {
        do {
            return
                try GGUFArchitecture.metadata(
                    from: ModelMetadata([
                        ("general.architecture", .string(family)),
                        ("\(family).block_count", .integer(2)),
                        ("\(family).embedding_length", .integer(64)),
                        ("\(family).attention.head_count", .integer(4))
                    ])
                )
                .ropePairing.rawValue
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                return "wrong error: \(error)"
            }
            return feature
        }
    }

    // MARK: - Sizes, so a silent drop fails

    @Test(
        arguments: [
            ("interleaved", GGUFFamily.interleavedFamilies.count, 44),
            ("halved", GGUFFamily.halvedFamilies.count, 70),
            ("sectioned", GGUFFamily.sectionedFamilies.count, 6),
            ("text-only sectioned", GGUFFamily.textOnlySectionedFamilies.count, 1),
            ("gated attention", GGUFFamily.gatedAttentionFamilies.count, 1),
            ("unrotated", GGUFFamily.unrotatedFamilies.count, 21),
            ("m-RoPE branching", GGUFFamily.sectionBranchingFamilies.count, 3),
            ("tanh GELU", GGUFFamily.tanhGeluFamilies.count, 16),
            ("unexpressible activation", GGUFFamily.unexpressibleActivations.count, 4)
        ])
    func `each table holds the number of names it held when it was transcribed`(
        table: String, actual: Int, expected: Int
    ) {
        // Two of these were already pinned and five were not, which is the gap:
        // a name deleted from an unpinned set literal is invisible in review and
        // changes what a checkpoint runs. `sectioned` and `unrotated` losing an
        // entry turns a refusal into `undecided`, which is still a refusal and
        // so survives every other test here; `tanh GELU` losing one turns a
        // GELU family into a SiLU family and nothing anywhere notices.
        #expect(actual == expected, "the \(table) table changed size")
    }

    // MARK: - Reachability

    @Test func `every family given an activation can actually reach one`() {
        // `openai-moe` sat in a rotary list under a name no converter writes,
        // and the comment on `tanhGeluFamilies` records the same trap from the
        // other side: `bloom`, `gpt2` and `mpt` run `ggml_gelu` and are
        // deliberately *absent* here, because their rotation is `absent` and
        // they are refused before an activation is consulted. So an entry that
        // no rotation reaches is not a harmless extra — it is an advertisement
        // of support that cannot be exercised, and the next reader will believe
        // it.
        let unreachable = GGUFFamily.tanhGeluFamilies.subtracting(Self.rotatableFamilies)
        #expect(unreachable.isEmpty, "activation stated for unrotatable: \(unreachable.sorted())")
    }

    @Test func `every family refused for its feed-forward can actually reach that refusal`() {
        // `arcee` is why this matters: llama.cpp rotates it in pairs and runs it
        // through a squared ReLU, so nothing else about it would be refused and
        // it would load as an ordinary SwiGLU llama. An entry here that no
        // rotation reaches would be refused for its rotation instead, and the
        // squared ReLU would go unnamed the day the rotation was decided.
        let unreachable = GGUFFamily.unexpressibleActivations.subtracting(Self.rotatableFamilies)
        #expect(unreachable.isEmpty, "refusal stated for unrotatable: \(unreachable.sorted())")
    }

    @Test func `the two activation sets name no family twice`() {
        // A family in both is refused, because the refusal is consulted first —
        // so the entry saying which non-linearity it runs is silently dead, and
        // implementing that non-linearity would not bring the family back.
        let both = GGUFFamily.tanhGeluFamilies.intersection(GGUFFamily.unexpressibleActivations)
        #expect(both.isEmpty, "in both activation tables: \(both.sorted())")
    }

    // MARK: - Every name in every table produces a named outcome

    @Test func `every family any table names resolves to one of the six answers`() {
        // The sweep the per-list tests cannot do: it walks the *union*, so a
        // name that drifted into two lists, or one whose activation lookup
        // returns something no branch expects, is caught wherever it sits. The
        // answer set is closed on purpose — anything outside it, including the
        // `wrong error:` marker, is a family the loader handles by accident.
        let permitted: Set<String> = [
            RotaryPairing.interleaved.rawValue, RotaryPairing.halved.rawValue,
            "sectioned rotary positions", "an architecture that is not rotated",
            "rotary pairing", "feed-forward activation"
        ]
        for family in Self.allNamedFamilies.sorted() {
            #expect(permitted.contains(outcome(of: family)), "\(family) → \(outcome(of: family))")
        }
    }

    @Test func `an unrotated or sectioned family never reaches an activation decision`() {
        // The invariant the `bloom`/`gpt2`/`mpt` omission rests on. If one of
        // these ever resolved to a pairing, its activation would be decided by
        // the fall-through — SiLU — for families llama.cpp runs through
        // `ggml_gelu`, which is fluent and wrong and is the exact failure this
        // whole table exists to prevent.
        for family in GGUFFamily.unrotatedFamilies.sorted() {
            #expect(outcome(of: family) == "an architecture that is not rotated", "\(family)")
        }
        for family in GGUFFamily.sectionedFamilies.sorted() {
            #expect(outcome(of: family) == "sectioned rotary positions", "\(family)")
        }
    }

    @Test(arguments: ["bloom", "gpt2", "mpt"])
    func `a GELU family left out of the activation table is still refused`(family: String) {
        // Named individually because the comment on `tanhGeluFamilies` names
        // them individually: all three run `ggml_gelu` and none is listed, on
        // the grounds that their rotation refuses them first. Moving any of them
        // out of `unrotatedFamilies` without adding it here would run it as a
        // SiLU model.
        #expect(outcome(of: family) == "an architecture that is not rotated")
        #expect(!GGUFFamily.tanhGeluFamilies.contains(family))
    }

    // MARK: - Every family that is run gets a stated non-linearity

    @Test func `every rotatable family states its non-linearity rather than inheriting one`() {
        // The fall-through, made visible. `activation(of:)` answers SiLU for
        // anything it has not been told about, which is the same *kind* of
        // inference the rotary table used to make — weaker, because a decoder
        // shipped after 2023 is overwhelmingly likely to be SwiGLU, but failing
        // the same way. This asserts the partition is total: every family the
        // loader will actually run is in exactly one of the three groups, so a
        // name that falls out of the GELU set falls into a group this test can
        // see rather than into silence.
        var geluTanh = 0
        var silu = 0
        var refused = 0
        for family in Self.rotatableFamilies {
            switch GGUFFamily.activation(of: family) {
                case .geluTanh: geluTanh += 1
                case .silu: silu += 1
                case nil: refused += 1
                case .some(let other):
                    Issue.record("\(family) resolved to \(other), which no table states")
            }
        }
        #expect(geluTanh == GGUFFamily.tanhGeluFamilies.count)
        #expect(refused == GGUFFamily.unexpressibleActivations.count)
        #expect(silu == Self.rotatableFamilies.count - geluTanh - refused)
        // Stated as a number so that a family moving between the groups fails
        // here as well as in the size table above: the two checks fail together
        // on a drop and separately on a move, which tells the two apart.
        #expect(silu == 97, "the number of families running on the SiLU default moved")
    }
}
