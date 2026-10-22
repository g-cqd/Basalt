import Foundation
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// The two kernels that let a decode step feed the next one, checked against the
/// host arithmetic they replace.
///
/// **Why this is the gate for the whole chained path.** Chaining is only a
/// speed-up if greedy decoding produces the same identifiers it produced before.
/// Checked through a generation that is one assertion — "the text is the same" —
/// over four hundred and eighty-two nodes, and it says nothing about *which* of
/// them changed. Checked here it is an exact claim about the two nodes that are
/// new: the argmax agrees with ``SamplingPolicy/argmax(_:)`` on every row,
/// including the rows where a tie decides the answer, and the gather agrees with
/// ``BlockDequantiser`` element for element.
///
/// Neither claim needs a tolerance. The argmax compares the same fp32 values
/// with the same operator, and the gather runs the same decoder the dequantise
/// kernels run — which is already checked against the host reference by
/// ``MetalDequantiseTests``.
@Suite("GPU sampling")
struct MetalSamplingTests {
    /// A table in `scheme`, holding values a checkpoint could hold.
    ///
    /// **The dense forms are built from numbers rather than from a byte
    /// pattern, and the reason is not tidiness.** A pattern of arbitrary bytes
    /// read as fp32 is mostly *subnormal* — the exponent field is whatever the
    /// pattern put there — and an Apple GPU flushes subnormals to zero where the
    /// host does not. That is a real difference and it is stated on
    /// ``MetalBackend/gather(row:from:scale:)``; it is also not what this test
    /// is about, and a fixture that made every dense comparison a subnormal
    /// comparison would be testing the flush and nothing else. The packed forms
    /// keep the byte pattern, because their decoders reconstruct a value from a
    /// scale and an integer and cannot produce a subnormal from ordinary bytes.
    ///
    /// - Complexity: O(*n*) in elements.
    private static func table(
        shape: [Int], scheme: QuantisationScheme, seed: UInt64
    ) throws -> TensorView {
        guard case .none(let type) = scheme else {
            return try MetalFixtures.tensor(
                shape: shape, scheme: scheme, seed: seed, name: "token_embd.weight")
        }
        let count = shape.reduce(1, *)
        var generator = SeededGenerator(seed: seed)
        var values = MutableTensor(
            dataType: type, shape: try TensorShape(shape))
        let numbers = (0 ..< count).map { _ in Float(generator.uniform() * 4 - 2) }
        switch type {
            case .float16:
                values.withMutableSpan(of: Float16.self) { span in
                    for index in 0 ..< count { span[index] = Float16(numbers[index]) }
                }
            default:
                values.withMutableSpan(of: Float.self) { span in
                    for index in 0 ..< count { span[index] = numbers[index] }
                }
        }
        let descriptor = try TensorDescriptor(
            name: "token_embd.weight", shape: try TensorShape(shape), quantisation: scheme,
            dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: values.bytes)
    }

    /// A row of `count` values from a reproducible stream.
    ///
    /// - Complexity: O(`count`).
    private func row(count: Int, seed: UInt64, magnitude: Float = 40) -> [Float] {
        var generator = SeededGenerator(seed: seed)
        return (0 ..< count)
            .map { _ in
                Float(generator.uniform() * 2 - 1) * magnitude
            }
    }

    @Test(
        "the device argmax is the host argmax, row for row",
        arguments: [1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1024, 49152])
    func matchesHost(count: Int) throws {
        guard let backend = MetalFixtures.backend() else { return }
        for seed in UInt64(0) ..< 4 {
            let values = row(count: count, seed: seed &* 977 &+ UInt64(count))
            #expect(try backend.argmax(of: values) == SamplingPolicy.argmax(values))
        }
    }

    /// **The case a reduction that took "some maximum" would pass anyway.** The
    /// row is deliberately full of duplicates of its own maximum, so an answer
    /// that is merely *a* largest index is right by luck about half the time and
    /// the tie rule is the only thing that makes it right every time.
    @Test("ties go to the lowest identifier, as they do on the host")
    func breaksTiesLow() throws {
        guard let backend = MetalFixtures.backend() else { return }
        for span in [2, 3, 8, 256, 257, 1000] {
            for period in [1, 2, 7, 64] {
                var values = [Float](repeating: -1, count: span)
                for index in stride(from: period % span, to: span, by: period) {
                    values[index] = 5
                }
                #expect(try backend.argmax(of: values) == SamplingPolicy.argmax(values))
            }
        }
    }

    /// A row a diverged model really produces. `>` is false against a NaN in
    /// every lane on both sides, so nothing wins and both answer zero.
    @Test("a row with no maximum answers zero on both sides")
    func handlesRowsWithNoMaximum() throws {
        guard let backend = MetalFixtures.backend() else { return }
        for filler in [Float.nan, -.infinity] {
            for count in [1, 5, 256, 4096] {
                let values = [Float](repeating: filler, count: count)
                #expect(try backend.argmax(of: values) == SamplingPolicy.argmax(values))
                #expect(try backend.argmax(of: values) == 0)
            }
        }
    }

    /// A NaN among finite values must not win, and must not stop a finite value
    /// from winning.
    @Test("a NaN never wins and never hides the winner")
    func ignoresNaN() throws {
        guard let backend = MetalFixtures.backend() else { return }
        var values = row(count: 1024, seed: 11)
        for index in stride(from: 0, to: 1024, by: 3) { values[index] = .nan }
        #expect(try backend.argmax(of: values) == SamplingPolicy.argmax(values))
        #expect(!values[try backend.argmax(of: values)].isNaN)
    }

    /// The extremes, because a strided reduction gets the ends wrong in
    /// different ways: the first index is what a sentinel decays to and the last
    /// is what a tail loop forgets.
    @Test("the first and the last identifier are both reachable")
    func reachesBothEnds() throws {
        guard let backend = MetalFixtures.backend() else { return }
        for count in [1, 2, 255, 256, 257, 49152] {
            for winner in [0, count - 1, count / 2] {
                var values = row(count: count, seed: 5)
                values[winner] = 1000
                #expect(try backend.argmax(of: values) == winner)
                #expect(try backend.argmax(of: values) == SamplingPolicy.argmax(values))
            }
        }
    }

    /// Suppression on the device is the host's `-infinity` mask: the same row
    /// masked and reduced on the host must give the same identifier.
    @Test("suppressing an identifier is masking it to negative infinity")
    func suppressesLikeAMask() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let count = 4096
        var values = row(count: count, seed: 21)
        // Put the top three where the test knows them, so suppression genuinely
        // has to move the answer rather than happening to leave it alone.
        values[100] = 900
        values[2000] = 800
        values[4095] = 700
        for forbidden in [[], [100], [100, 2000], [100, 2000, 4095], [7]] {
            var masked = values
            for identifier in forbidden { masked[identifier] = -.infinity }
            #expect(
                try backend.argmax(of: values, forbidding: forbidden)
                    == SamplingPolicy.argmax(masked))
        }
    }

    /// The gather is the decode step's other new node, and its contract is the
    /// host gather's: one row of the table, widened, times the scale.
    ///
    /// The MLX pairs are here for a reason worth stating: they are the packings
    /// whose scale and bias live in sibling planes, and this suite is what says
    /// the extra two buffers a gather binds for them are indexed by the same
    /// token the weight plane is. A wrong `groupsPerRow` would read another
    /// row's scale and produce a fluent embedding for the wrong word.
    @Test(
        "a gathered row is the row the host dequantiser produces",
        arguments: [
            QuantisationScheme.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_K, .q5_K, .q6_K,
            .mlxAffine(bits: 4, groupSize: 32), .mlxAffine(bits: 4, groupSize: 64),
            .mlxAffine(bits: 8, groupSize: 32), .mlxAffine(bits: 8, groupSize: 64),
            .none(.float16), .none(.float32)
        ])
    func gathersLikeTheHost(scheme: QuantisationScheme) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let width = 256
        let rows = 12
        let table = try Self.table(shape: [width, rows], scheme: scheme, seed: 4242)
        for token in [0, 1, rows / 2, rows - 1] {
            for scale in [Float(1), 24] {
                var hidden = MutableTensor(
                    dataType: .float32, shape: try TensorShape([width, 1]))
                var scratch = MutableTensor(
                    dataType: .float32, shape: try TensorShape([width]))
                try LanguageModel.gather(
                    token: token, from: table, width: width, scale: scale, index: 0,
                    into: &hidden, row: &scratch)
                let expected = try hidden.toFloat32Array()
                let produced = try backend.gather(row: token, from: table, scale: scale)
                #expect(produced.count == expected.count)
                #expect(produced == expected)
            }
        }
    }

    /// A table wrapped at an arbitrary byte offset inside its page, which is
    /// where every real checkpoint's embeddings live.
    @Test("a gather reads the right row from a table that starts mid-page")
    func gathersFromAMisalignedTable() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let width = 128
        let rows = 9
        let table = try MetalFixtures.misalignedTensor(
            shape: [width, rows], scheme: .q8_0, seed: 99)
        for token in 0 ..< rows {
            var hidden = MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
            var scratch = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
            try LanguageModel.gather(
                token: token, from: table, width: width, scale: 1, index: 0, into: &hidden,
                row: &scratch)
            #expect(try backend.gather(row: token, from: table) == hidden.toFloat32Array())
        }
    }

    /// The refusal that used to cost every MLX checkpoint its chained decode.
    ///
    /// **This is a regression test for a reason that was wrong, not for a bug.**
    /// The chain declined an MLX table because a gather "would have to index
    /// [the sibling planes] from a token the host never sees" — true, and no
    /// obstacle: ``MetalPacking/gemv`` indexes the same planes from a row index
    /// the host has not seen either, once per output row of every projection in
    /// the model. So the assertion is not that some kernel exists; it is that
    /// asking the chain's own row description for a gather *returns* one, at
    /// every bit width and group size MLX writes, and that its unit count is the
    /// one the packing's decoder expects.
    @Test("the chain's row table yields a gather for every MLX packing")
    func describesAGatherForMLXTables() throws {
        for scheme in MetalFixtures.mlxSchemes {
            let width = 256
            let table = try MetalFixtures.tensor(
                shape: [width, 5], scheme: scheme, seed: 7, name: "token_embd.weight")
            let described = try MetalDecodeChain.RowTable(of: table) { what in
                .unsupportedOperation(backend: "test", operation: what)
            }
            let packing = try #require(MetalPacking.of(scheme))
            let chosen = try described.kernel(atOffset: 0) { what in
                .unsupportedOperation(backend: "test", operation: what)
            }
            #expect(chosen.kernel == packing.gather)
            #expect(chosen.unitCount == width / packing.weightsPerUnit)
            // The two numbers that turn a device-side token into a plane index.
            // A wrong `groupsPerRow` reads another row's scale, which decodes to
            // a plausible embedding for the wrong word.
            #expect(described.groupSize == scheme.blockElementCount)
            #expect(described.groupsPerRow == width / scheme.blockElementCount)
        }
    }
}
