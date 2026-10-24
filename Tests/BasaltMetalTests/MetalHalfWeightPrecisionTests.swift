import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// The per-operation matrix multiply with fp16 weights must keep fp32 activations as they are.
///
/// Rounding an activation to half is an extra step the caller did not ask for, and it is not harmless: the first operand of an fp32
/// `70000 * 1` is finite while its half is infinite, `4095.0005` loses its low digits, and `1e-8` is below half's smallest
/// subnormal. With identity weights every output must equal its input to the bit, for the single-row GEMV and for the tiled GEMM
/// alike, on rows that fill a tile and rows that do not, and on weights that start off any alignment.
@Suite("Metal half-weight matrix multiply precision")
struct MetalHalfWeightPrecisionTests {
    /// The next float above one, the next above 4095, a value past half's range, and one below half's subnormals.
    private static let special: [Float] = [Float(1).nextUp, Float(4095).nextUp, 70_000, 1e-8]

    private func float32Tensor(_ values: [Float], shape: [Int]) throws -> TensorView {
        let descriptor = try TensorDescriptor(
            name: "input", shape: try TensorShape(shape), quantisation: .none(.float32), dataOffset: 0)
        var data = Data(capacity: values.count * 4)
        for value in values {
            var bits = value.bitPattern.littleEndian
            for _ in 0 ..< 4 {
                data.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        return try TensorView(descriptor: descriptor, bytes: data)
    }

    /// `size` by `size` identity in fp16, starting `lead` bytes into its backing so that its address is not aligned.
    private func identity(_ size: Int, lead: Int) throws -> TensorView {
        let descriptor = try TensorDescriptor(
            name: "identity", shape: try TensorShape([size, size]), quantisation: .none(.float16), dataOffset: 0)
        var data = Data(count: lead)
        for row in 0 ..< size {
            for column in 0 ..< size {
                let bits = row == column ? Float16(1).bitPattern : Float16(0).bitPattern
                data.append(UInt8(truncatingIfNeeded: bits))
                data.append(UInt8(truncatingIfNeeded: bits >> 8))
            }
        }
        return try TensorView(descriptor: descriptor, bytes: data[lead...])
    }

    /// Rows 1 (the GEMV), 2 and 3, and 17 and 65 (tile tails), against an inner width that is a multiple of four and one that is
    /// not, and weights on and off an aligned address.
    @Test(
        arguments: [1, 2, 3, 17, 65],
        [(size: 4, lead: 0), (size: 6, lead: 0), (size: 8, lead: 3), (size: 5, lead: 3)])
    func `fp32 activations survive fp16 identity weights to the bit`(rows: Int, layout: (size: Int, lead: Int)) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (size, lead) = layout
        var values: [Float] = []
        for row in 0 ..< rows {
            for column in 0 ..< size {
                let value = Self.special[(row + column) % Self.special.count]
                values.append(row % 2 == 0 ? value : -value)
            }
        }
        let request = try MatrixMultiplyRequest(
            input: try float32Tensor(values, shape: [size, rows]), weights: try identity(size, lead: lead), bias: nil)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &output)
        let produced = try output.toFloat32Array()
        #expect(produced.count == values.count)
        let differing = zip(produced, values).enumerated().filter { $0.element.0.bitPattern != $0.element.1.bitPattern }
        #expect(
            differing.isEmpty,
            "\(differing.count) of \(values.count) outputs differ at \(rows) rows of \(size): first \(differing.first.map { "\($0.element.0) for \($0.element.1)" } ?? "")"
        )
    }
}
