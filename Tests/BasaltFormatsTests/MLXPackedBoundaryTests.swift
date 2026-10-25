import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// The trust boundary of MLX's packed layout: how a header-declared bit width, shard placement and companion plane (scales and
/// biases) become a tensor placement. Every fixture is a few hundred bytes written by `MLXPackedFixture`.
@Suite("MLX packed layout boundary")
struct MLXPackedBoundaryTests {
    private func load(_ fixture: MLXPackedFixture) throws -> ModelWeights {
        let directory = try fixture.write()
        defer { try? FileManager.default.removeItem(at: directory) }
        return try MLXFormat.load(at: directory)
    }

    /// The refusal a load produces, or nil if it loaded.
    private func refusal(_ fixture: MLXPackedFixture) throws -> EngineError? {
        do {
            _ = try load(fixture)
            return nil
        } catch let error as EngineError {
            return error
        } catch {
            Issue.record("a refusal that is not an EngineError: \(error)")
            return .malformedField("\(error)")
        }
    }

    private func baseline(bits: Int = 4) -> MLXPackedFixture {
        var fixture = MLXPackedFixture(bits: bits)
        let tensors = MLXPackedFixture.quantised("m", bits: bits)
        fixture.shards = [[tensors.weight, tensors.scales, tensors.biases]]
        return fixture
    }

    private func decoded(_ weights: ModelWeights, _ name: String) throws -> [Float] {
        let view = try weights.view(of: name)
        var output = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &output)
        return try output.toFloat32Array()
    }

    private func message(_ error: EngineError?) -> String {
        switch error {
            case .unsupportedQuantisation(let text)?, .malformedField(let text)?: text
            case .some(let other): "\(other)"
            case nil: ""
        }
    }

    // MARK: - Controls: what must keep working

    @Test func `a packed tensor in one shard loads, reports weights not words, and decodes through its own planes`()
        throws
    {
        let weights = try load(baseline())
        let descriptor = try weights.descriptor(of: "m.weight")
        #expect(descriptor.shape.dimensions == [128, 4])
        #expect(descriptor.quantisation == .mlxAffine(bits: 4, groupSize: 64))
        #expect(!weights.contains("m.scales") && !weights.contains("m.biases"))
        let values = try decoded(weights, "m.weight")
        // Row r, group c holds scale (2r + c + 1) and bias 0.5; every packed field is 1.
        let expected = (0 ..< 4 * 128).map { Float(($0 / 64) + 1) + 0.5 }
        #expect(values == expected)
    }

    @Test func `a weight and both planes in the second shard load and decode from that shard`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        let other = MLXPackedFixture.quantised("o")
        fixture.shards = [[other.weight, other.scales, other.biases], [tensors.weight, tensors.scales, tensors.biases]]
        let weights = try load(fixture)
        #expect(try decoded(weights, "m.weight") == (0 ..< 4 * 128).map { Float(($0 / 64) + 1) + 0.5 })
        #expect(try decoded(weights, "o.weight") == (0 ..< 4 * 128).map { Float(($0 / 64) + 1) + 0.5 })
    }

    @Test func `a weight with one plane and not the other is still refused`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        fixture.shards = [[tensors.weight, tensors.scales]]
        #expect(message(try refusal(fixture)).contains("one quantisation plane"))
    }

    // MARK: - The bit width

    /// MLX supports 1, 2, 3, 4, 5, 6 and 8 bits (ml-explore/mlx `affine_quantize`). The decoder reads the widths that divide a
    /// 32-bit word. Anything else is refused by name at load, and never by a trap or by an unrelated byte-count mismatch.
    @Test(arguments: [-4, 7, 9, 16, 33, 64, Int.max, Int.min])
    func `a bit width MLX does not define is refused by name`(bits: Int) throws {
        var fixture = baseline()
        fixture.quantisationConfiguration = (bits, 64)
        let text = message(try refusal(fixture))
        #expect(text.contains("\(bits) bits"), "refusal was: \(text)")
    }

    @Test(arguments: [3, 5, 6])
    func `a width MLX defines but the decoder cannot read is refused naming the width not a byte count`(bits: Int)
        throws
    {
        var fixture = MLXPackedFixture(bits: bits)
        let tensors = MLXPackedFixture.quantised("m", bits: bits)
        fixture.shards = [[tensors.weight, tensors.scales, tensors.biases]]
        let error = try refusal(fixture)
        guard case .unsupportedQuantisation(let text)? = error else {
            Issue.record("expected a named quantisation refusal, got \(String(describing: error))")
            return
        }
        #expect(text.contains("\(bits) bits"))
    }

    /// Zero is its own test because it used to be a division by zero, which ends the process rather than failing a test.
    @Test func `a zero bit width is refused and does not divide by zero`() throws {
        var fixture = baseline()
        fixture.quantisationConfiguration = (0, 64)
        #expect(message(try refusal(fixture)).contains("0 bits"))
    }

    @Test(arguments: Array(1 ... 8))
    func `the loader accepts exactly the widths the decoder decodes`(bits: Int) throws {
        var fixture = MLXPackedFixture(bits: bits)
        let tensors = MLXPackedFixture.quantised("m", bits: bits)
        fixture.shards = [[tensors.weight, tensors.scales, tensors.biases]]
        let directory = try fixture.write()
        defer { try? FileManager.default.removeItem(at: directory) }
        guard let weights = try? MLXFormat.load(at: directory) else {
            // Refused at load: the decoder must also not be able to read this width.
            #expect(32 % bits != 0 || bits == 7, "width \(bits) is decodable but the loader refused it")
            return
        }
        #expect(32 % bits == 0, "the loader accepted width \(bits), which the decoder refuses")
        _ = try decoded(weights, "m.weight")
    }

    @Test func `a header extent that overflows when unpacked is refused and does not trap`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        let huge = MLXPackedFixture.Tensor(
            name: "m.weight", dtype: "U32", shape: [1, Int.max / 4 + 1], data: Data(count: 4))
        fixture.shards = [[huge, tensors.scales, tensors.biases]]
        #expect(try refusal(fixture) != nil)
    }

    // MARK: - Which shard the planes are in

    /// Planes are stored as offsets into the weight's own file, so planes from another shard would be read from the wrong
    /// bytes. Header length equality is not file identity: two shards with the same names have the same header length.
    @Test func `planes in a different shard than their weight are refused and never read from the weight's file`()
        throws
    {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        fixture.shards = [[tensors.weight], [tensors.scales, tensors.biases]]
        let text = message(try refusal(fixture))
        #expect(text.contains("m.weight") && text.contains("shard"), "refusal was: \(text)")
    }

    @Test func `scales and biases in two different shards with equal header lengths are refused`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        fixture.shards = [[tensors.weight], [tensors.scales], [tensors.biases]]
        fixture.headerPadding = [0, 0, 0]
        #expect(message(try refusal(fixture)).contains("shard"))
    }

    // MARK: - The plane dtype and size

    @Test(arguments: ["BF16", "F32"])
    func `planes that are not fp16 are refused naming their dtype, not decoded as halves`(dtype: String) throws {
        var fixture = MLXPackedFixture(bits: 4)
        let tensors = MLXPackedFixture.quantised("m", planeDtype: dtype)
        fixture.shards = [[tensors.weight, tensors.scales, tensors.biases]]
        let text = message(try refusal(fixture))
        #expect(text.contains(dtype) && text.contains("m"), "refusal was: \(text)")
    }

    @Test func `planes smaller than the weight's group count are refused before any slice can run past them`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        let short = { (plane: MLXPackedFixture.Tensor) in
            MLXPackedFixture.Tensor(
                name: plane.name, dtype: plane.dtype, shape: [4, 1], data: plane.data.prefix(plane.data.count - 8))
        }
        fixture.shards = [[tensors.weight, short(tensors.scales), short(tensors.biases)]]
        #expect(try refusal(fixture) != nil)
    }

    @Test func `a short byte range cannot hide behind the correct declared plane shape`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        let shortened = { (plane: MLXPackedFixture.Tensor) in
            MLXPackedFixture.Tensor(
                name: plane.name, dtype: plane.dtype, shape: plane.shape,
                data: plane.data.prefix(plane.data.count / 2))
        }
        fixture.shards = [[tensors.weight, shortened(tensors.scales), shortened(tensors.biases)]]
        #expect(try refusal(fixture) != nil)
    }

    @Test func `planes with the right byte count but another shape are refused`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        let transposed = { (plane: MLXPackedFixture.Tensor) in
            MLXPackedFixture.Tensor(name: plane.name, dtype: plane.dtype, shape: [2, 4], data: plane.data)
        }
        fixture.shards = [[tensors.weight, transposed(tensors.scales), transposed(tensors.biases)]]
        #expect(try refusal(fixture) != nil)
    }

    @Test func `scales and biases of different shapes are refused`() throws {
        var fixture = baseline()
        let tensors = MLXPackedFixture.quantised("m")
        let reshaped = MLXPackedFixture.Tensor(
            name: tensors.biases.name, dtype: "F16", shape: [8], data: tensors.biases.data)
        fixture.shards = [[tensors.weight, tensors.scales, reshaped]]
        #expect(try refusal(fixture) != nil)
    }

    // MARK: - Names

    /// A plain tensor, so that nothing but the duplicate itself can refuse the load: a duplicated packed weight would also be
    /// caught by the shard rule, which names the same files.
    @Test func `a tensor name that appears in two shards is refused naming both, not resolved by order`() throws {
        var fixture = baseline()
        let norm = { (value: UInt8) in
            MLXPackedFixture.Tensor(
                name: "norm.weight", dtype: "F16", shape: [4], data: Data(repeating: value, count: 8))
        }
        fixture.shards = [[norm(0x3C)], [norm(0x40)]]
        fixture.quantisationConfiguration = nil
        let text = message(try refusal(fixture))
        #expect(
            text.contains("norm.weight") && text.contains("model-00001") && text.contains("model-00002"),
            "refusal was: \(text)")
    }
}
