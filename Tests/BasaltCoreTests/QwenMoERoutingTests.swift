import Foundation
import Testing

@testable import BasaltCore

/// Hand-worked and adversarial rows for the Qwen3.5 routed-expert router. Every expectation here is derived from the
/// definition (softmax over all experts, top-k of the probabilities, renormalise the selected ones), not from the implementation.
@Suite("Qwen MoE routing")
struct QwenMoERoutingTests {
    private func route(_ logits: [Float], topK: Int) throws -> MoERoutingSelection {
        try logits.withUnsafeBufferPointer { buf in
            try QwenMoERouting.route(logits: unsafe buf.span, topK: topK)
        }
    }

    private func close(_ actual: Float, _ expected: Float, relative: Float = 2e-7) -> Bool {
        abs(actual - expected) <= relative * abs(expected)
    }

    /// Logits `ln 1 ... ln 4` give probabilities 0.1, 0.2, 0.3, 0.4; the best two renormalise to 4/7 and 3/7.
    @Test func `the selected probabilities are renormalised to sum to one`() throws {
        let selection = try route([1, 2, 3, 4].map { Float(Foundation.log(Double($0))) }, topK: 2)
        #expect(selection.experts == [3, 2])
        #expect(close(selection.weights[0], 4.0 / 7.0))
        #expect(close(selection.weights[1], 3.0 / 7.0))
        // Raw softmax probabilities of the two (0.4 and 0.3) would sum to 0.7.
        #expect(close(selection.weights.reduce(0, +), 1, relative: 1e-6))
    }

    @Test func `a gate that is a softmax over every expert is not a sigmoid`() throws {
        // softmax: p = (e^10, 1, 1, e^-10)/Z, selected {0, then the lower of the tied ones}, weight e^10/(e^10 + 1).
        // A sigmoid gate would give sigma(10) / (sigma(10) + sigma(0)) = 2/3.
        let selection = try route([10, 0, 0, -10], topK: 2)
        #expect(selection.experts == [0, 1])
        #expect(close(selection.weights[0], Float(22026.465794806718 / 22027.465794806718)))
        #expect(close(selection.weights[1], Float(1.0 / 22027.465794806718)))
    }

    @Test func `top one always carries the whole weight`() throws {
        let selection = try route([0.5, -2, 7, 3], topK: 1)
        #expect(selection.experts == [2])
        #expect(selection.weights == [1])
    }

    @Test func `selecting every expert returns the full softmax`() throws {
        let selection = try route([0, 0, 0], topK: 3)
        #expect(selection.experts == [0, 1, 2])
        #expect(selection.weights.map(\.bitPattern) == [Float(1) / 3, Float(1) / 3, Float(1) / 3].map(\.bitPattern))
    }

    /// Which of several equal probabilities a backend keeps is unspecified upstream (torch.topk, ggml argsort); this
    /// implementation fixes it, so a replay is deterministic: the lower expert index comes first.
    @Test func `equal probabilities keep the lower expert index first and at the boundary`() throws {
        #expect(try route([1, 1, 1, 1], topK: 2).experts == [0, 1])
        let boundary = try route([5, 2, 2, 2], topK: 2)
        #expect(boundary.experts == [0, 1])
        // p0 : p1 = e^3 : 1, so the weights are sigma(3) and 1 - sigma(3).
        #expect(close(boundary.weights[0], 0.9525741268224334))
        #expect(close(boundary.weights[1], 0.04742587317756678))
    }

    @Test func `the selection does not depend on a common offset that float can hold exactly`() throws {
        let base = try route([1, 2, 3, 4, 3], topK: 3)
        let shifted = try route([1001, 1002, 1003, 1004, 1003], topK: 3)
        #expect(base == shifted)
        #expect(base.experts == [3, 2, 4])
    }

    @Test func `extreme finite logits neither overflow nor produce a non number`() throws {
        let spread = try route([3.0e38, -3.0e38], topK: 2)
        #expect(spread.experts == [0, 1])
        #expect(spread.weights == [1, 0])
        let reversed = try route([-3.0e38, 3.0e38, -3.0e38], topK: 2)
        #expect(reversed.experts == [1, 0])
        #expect(reversed.weights == [1, 0])
        let equal = try route([3.0e38, 3.0e38], topK: 2)
        #expect(equal.weights == [0.5, 0.5])
    }

    @Test func `a masked expert has probability zero and is chosen only after every finite one`() throws {
        let only = try route([-.infinity, 0, -.infinity], topK: 1)
        #expect(only.experts == [1])
        #expect(only.weights == [1])
        let padded = try route([-.infinity, 0, -.infinity], topK: 2)
        #expect(padded.experts == [1, 0])
        #expect(padded.weights == [1, 0])
    }

    @Test func `weights keep single precision`() throws {
        let weight = try #require(try route([0, 0, 0], topK: 3).weights.first)
        #expect(weight == Float(1) / 3)
        #expect(Float(Float16(weight)) != weight)
    }

    @Test func `the same row routes to the same selection every time`() throws {
        let row: [Float] = [0.3, -1.2, 4.4, 4.4, 2.5, -0.1, 4.4, 0.0]
        let first = try route(row, topK: 4)
        for _ in 0 ..< 20 { #expect(try route(row, topK: 4) == first) }
    }

    @Test(arguments: [
        ([Float](), 1), ([1, 2], 0), ([1, 2], -1), ([1, 2], 3), ([1, 2], Int.max), ([1, 2], Int.min)
    ])
    func `an empty row or a top k outside one to the expert count is refused`(row: [Float], topK: Int) {
        #expect(throws: EngineError.invalidShape(dimensions: [row.count, topK])) { try route(row, topK: topK) }
    }

    @Test(arguments: [
        ([Float.nan, 0], 0), ([0, .nan], 1), ([0, 1, .infinity], 2), ([.infinity, .infinity], 0), ([0, -.nan], 1)
    ])
    func `a logit that is not a number or is positive infinity is refused naming its position`(
        row: [Float], index: Int
    ) {
        do {
            _ = try route(row, topK: 1)
            Issue.record("a row with a non-finite logit was routed")
        } catch {
            guard case EngineError.malformedField(let message) = error else {
                Issue.record("unexpected refusal: \(error)")
                return
            }
            #expect(message.contains("logit \(index) "))
        }
    }

    @Test func `a row with no finite logit has no probabilities and is refused`() {
        #expect(throws: EngineError.self) { try route([-.infinity, -.infinity], topK: 1) }
    }
}
