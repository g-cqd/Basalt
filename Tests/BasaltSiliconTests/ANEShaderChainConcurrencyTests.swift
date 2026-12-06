import BasaltSilicon
import Foundation
import Testing

@Suite("ANEShaderChain transactional concurrency", .serialized)
struct ANEShaderChainConcurrencyTests {
    /// `out = x + x` on a `[1, 16, 1, 16]` FP16 tensor, with no resident state.
    private static let doublingMIL = """
        program(1.3)
        [buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]
        {
          func main<ios18>(tensor<fp16, [1, 16, 1, 16]> x) {
            tensor<fp16, [1, 16, 1, 16]> out = add(x=x, y=x)[name=string("out")];
          } -> (out);
        }
        """

    @Test("concurrent run() calls on one chain each read back exactly their own inputs' result")
    func concurrentRunsNeverInterleave() async throws {
        guard ANEShaderChain.isAvailable else { return }
        let chain = try ANEShaderChain(
            stages: [.init(milText: Self.doublingMIL)], deviceMask: .aneAndCPU)

        let mismatches = try await withThrowingTaskGroup(of: Int.self) { group in
            for worker in 1 ... 8 {
                group.addTask {
                    var bad = 0
                    for iteration in 1 ... 6 {
                        let value = Float16(Float(worker * 8 + iteration) * 0.125)
                        let input = [Float16](repeating: value, count: 256)
                        let data = input.withUnsafeBytes { raw in unsafe Data(raw) }
                        let out = try chain.run(inputs: [("x", data)], outputFP16Count: 256)
                        let expected = Float(value) * 2
                        if out.count != 256 || out.contains(where: { abs(Float($0) - expected) > 1e-2 }) {
                            bad += 1
                        }
                    }
                    return bad
                }
            }
            var total = 0
            for try await count in group { total += count }
            return total
        }
        #expect(mismatches == 0)
    }

    @Test("run() rejects an input name the chain does not bind, leaving the chain usable")
    func runRejectsUnknownInputAndStaysUsable() throws {
        guard ANEShaderChain.isAvailable else { return }
        let chain = try ANEShaderChain(
            stages: [.init(milText: Self.doublingMIL)], deviceMask: .aneAndCPU)
        let data = [Float16](repeating: 1, count: 256).withUnsafeBytes { raw in unsafe Data(raw) }

        #expect(throws: SiliconError.self) {
            _ = try chain.run(inputs: [("nope", data)], outputFP16Count: 256)
        }
        let out = try chain.run(inputs: [("x", data)], outputFP16Count: 256)
        #expect(abs(Float(out[0]) - 2) < 1e-2)
    }
}
