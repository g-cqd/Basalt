import BasaltBackends
import BasaltCore
import Foundation
import Testing

@Suite("Qwen3.5 MoE feed-forward execution (slice E1)")
struct QwenMoEFeedForwardTests {
    private static func makeView(name: String, shape: [Int], values: [Float]) throws -> TensorView {
        let tensorShape = try TensorShape(shape)
        var tensor = MutableTensor(dataType: .float32, shape: tensorShape)
        tensor.withMutableSpan(of: Float.self) { dest in
            for i in 0 ..< values.count { dest[i] = values[i] }
        }
        return try tensor.view(named: name)
    }

    /// Independent brute-force float32 oracle matching `Qwen3_5MoeSparseMoeBlock` (transformers a672eb5).
    private static func oracle(
        input: [[Float]],
        router: [[Float]],  // [expert][hidden]
        experts: [(gate: [[Float]], up: [[Float]], down: [[Float]])],
        shared: (gate: [[Float]], up: [[Float]], down: [[Float]], scalarGate: [Float])?,
        topK: Int
    ) -> [[Float]] {
        func matvec(_ m: [[Float]], _ x: [Float]) -> [Float] {
            m.map { row in zip(row, x).reduce(Float(0)) { $0 + $1.0 * $1.1 } }
        }
        func swiglu(_ x: [Float], _ e: (gate: [[Float]], up: [[Float]], down: [[Float]])) -> [Float] {
            let g = matvec(e.gate, x).map { v -> Float in v / (1 + exp(-v)) }
            let u = matvec(e.up, x)
            let prod = zip(g, u).map(*)
            return matvec(e.down, prod)
        }
        return input.map { x in
            let logits = matvec(router, x)
            let maxL = logits.max()!
            let exps = logits.map { exp($0 - maxL) }
            let sumE = exps.reduce(Float(0), +)
            let probs = exps.map { $0 * (1 / sumE) }
            let ranked = probs.enumerated()
                .sorted { a, b in
                    a.element != b.element ? a.element > b.element : a.offset < b.offset
                }
                .prefix(topK)
            let norm = ranked.reduce(Float(0)) { $0 + $1.element }
            var acc = [Float](repeating: 0, count: x.count)
            for item in ranked {
                let w = item.element / norm
                let eOut = swiglu(x, experts[item.offset])
                for d in 0 ..< x.count { acc[d] += w * eOut[d] }
            }
            if let shared {
                let z = zip(shared.scalarGate, x).reduce(Float(0)) { $0 + $1.0 * $1.1 }
                let s = 1 / (1 + exp(-z))
                let sOut = swiglu(x, (shared.gate, shared.up, shared.down))
                for d in 0 ..< x.count { acc[d] += s * sOut[d] }
            }
            return acc
        }
    }

    @Test func `routed and sigmoid-gated shared expert matches independent oracle across multi-token batch`() throws {
        let hidden = 4
        let inter = 6
        let expertCount = 5
        let topK = 2
        let tokens = 3

        let inputRows: [[Float]] = [
            [0.4, -0.3, 0.8, -0.1],
            [-0.6, 0.5, 0.2, 0.7],
            [0.1, 0.9, -0.4, 0.3]
        ]
        let routerRows: [[Float]] = (0 ..< expertCount)
            .map { e in
                (0 ..< hidden).map { d in Float(((e * 7 + d * 3) % 11) - 5) * 0.25 }
            }
        var expertData: [(gate: [[Float]], up: [[Float]], down: [[Float]])] = []
        var expertViews: [QwenMoEFeedForward.ExpertWeights] = []
        for e in 0 ..< expertCount {
            let g = (0 ..< inter)
                .map { r in
                    (0 ..< hidden).map { c in Float(((e * 13 + r * 5 + c * 2) % 9) - 4) * 0.15 }
                }
            let u = (0 ..< inter)
                .map { r in
                    (0 ..< hidden).map { c in Float(((e * 11 + r * 3 + c * 7) % 9) - 4) * 0.15 }
                }
            let d = (0 ..< hidden)
                .map { r in
                    (0 ..< inter).map { c in Float(((e * 17 + r * 7 + c * 5) % 9) - 4) * 0.15 }
                }
            expertData.append((g, u, d))
            expertViews.append(
                QwenMoEFeedForward.ExpertWeights(
                    gate: try Self.makeView(name: "e\(e).gate", shape: [hidden, inter], values: g.flatMap { $0 }),
                    up: try Self.makeView(name: "e\(e).up", shape: [hidden, inter], values: u.flatMap { $0 }),
                    down: try Self.makeView(name: "e\(e).down", shape: [inter, hidden], values: d.flatMap { $0 })
                ))
        }
        let sharedGate = (0 ..< inter).map { r in (0 ..< hidden).map { c in Float((r + c) % 5 - 2) * 0.2 } }
        let sharedUp = (0 ..< inter).map { r in (0 ..< hidden).map { c in Float((r * 2 + c) % 5 - 2) * 0.2 } }
        let sharedDown = (0 ..< hidden).map { r in (0 ..< inter).map { c in Float((r + c * 3) % 5 - 2) * 0.2 } }
        let sharedScalarGate: [Float] = [0.5, -0.3, 0.2, 0.8]

        let inputView = try Self.makeView(
            name: "x", shape: [hidden, tokens], values: inputRows.flatMap { $0 })
        let routerView = try Self.makeView(
            name: "router", shape: [hidden, expertCount], values: routerRows.flatMap { $0 })
        let sharedView = QwenMoEFeedForward.SharedExpertWeights(
            expert: QwenMoEFeedForward.ExpertWeights(
                gate: try Self.makeView(name: "s.gate", shape: [hidden, inter], values: sharedGate.flatMap { $0 }),
                up: try Self.makeView(name: "s.up", shape: [hidden, inter], values: sharedUp.flatMap { $0 }),
                down: try Self.makeView(name: "s.down", shape: [inter, hidden], values: sharedDown.flatMap { $0 })
            ),
            gate: try Self.makeView(name: "s.scalar_gate", shape: [hidden, 1], values: sharedScalarGate)
        )

        let dispatcher = BackendDispatcher(backends: [ReferenceBackend()])
        let actual = try QwenMoEFeedForward.forward(
            input: inputView,
            weights: QwenMoEFeedForward.LayerWeights(
                router: routerView, experts: expertViews, sharedExpert: sharedView),
            topK: topK,
            dispatcher: dispatcher
        )
        let actualValues = try actual.toFloat32Array()
        let expected =
            Self.oracle(
                input: inputRows,
                router: routerRows,
                experts: expertData,
                shared: (sharedGate, sharedUp, sharedDown, sharedScalarGate),
                topK: topK
            )
            .flatMap { $0 }

        #expect(actualValues.count == expected.count)
        for i in 0 ..< expected.count {
            #expect(abs(actualValues[i] - expected[i]) < 1e-5, "mismatch at \(i): \(actualValues[i]) vs \(expected[i])")
        }
    }

    @Test func `unselected experts are never dispatched`() throws {
        // Expert 0 has strongly positive logit, expert 1 has strongly negative logit; with topK = 1,
        // expert 1's weights must never be read by the backend.
        let hidden = 2
        let inter = 2
        let inputView = try Self.makeView(name: "x", shape: [hidden, 1], values: [1, 0])
        let routerView = try Self.makeView(name: "router", shape: [hidden, 2], values: [10, 0, -10, 0])
        let e0 = QwenMoEFeedForward.ExpertWeights(
            gate: try Self.makeView(name: "e0.gate", shape: [hidden, inter], values: [1, 0, 0, 1]),
            up: try Self.makeView(name: "e0.up", shape: [hidden, inter], values: [1, 0, 0, 1]),
            down: try Self.makeView(name: "e0.down", shape: [inter, hidden], values: [1, 0, 0, 1])
        )
        let e1 = QwenMoEFeedForward.ExpertWeights(
            gate: try Self.makeView(name: "e1.gate", shape: [hidden, inter], values: [1, 0, 0, 1]),
            up: try Self.makeView(name: "e1.up", shape: [hidden, inter], values: [1, 0, 0, 1]),
            down: try Self.makeView(name: "e1.down", shape: [inter, hidden], values: [1, 0, 0, 1])
        )
        // FailingReferenceBackend would throw if e1.gate were ever dispatched!
        let backend = FailingReferenceBackend(at: "e1.gate")
        let dispatcher = BackendDispatcher(backends: [backend])
        let result = try QwenMoEFeedForward.forward(
            input: inputView,
            weights: QwenMoEFeedForward.LayerWeights(router: routerView, experts: [e0, e1]),
            topK: 1,
            dispatcher: dispatcher
        )
        #expect(try result.toFloat32Array().count == hidden)
    }
}
