import Foundation

/// Host-side execution of one Qwen3.5 sparse Mixture-of-Experts feed-forward block (`qwen3_5_moe_text`):
///
///     y(x) = Σ_{e ∈ topK(softmax(router(x)))} w_e · FFN_e(x)
///          + sigmoid(shared_gate(x)) · FFN_shared(x)
///
/// Provenance: `Qwen3_5MoeSparseMoeBlock` in `huggingface/transformers` @ `a672eb5f474b8b30173e9f96eab66adf292da635`.
///
/// Key semantics enforced:
/// - Routing runs through ``QwenMoERouting/route(logits:topK:)`` (single-precision softmax over all experts,
///   descending `topK`, unconditional renormalisation, deterministic lower-index tie break, NaN/+inf refusal).
/// - Each selected expert runs SwiGLU (`down(silu(gate(x)) * up(x))`) on the slice of the stacked 3D/per-expert
///   weight tensors without expanding unused experts to dense matrices.
/// - The optional shared expert runs SwiGLU and is scaled per token by `sigmoid(dot(shared_gate_weight, x))`.
/// - All accumulations run in float32.
public enum QwenMoEFeedForward {
    /// Weight views for one Qwen3.5 MoE layer.
    public struct LayerWeights: Sendable {
        /// `[hidden, expertCount]` router projection (`ffn_gate_inp.weight` / `mlp.gate.weight`).
        public let router: TensorView
        /// Per-expert SwiGLU triplets (`gate`, `up`, `down`), indexed `0..<expertCount`.
        /// Each `gate`/`up` has shape `[hidden, expertIntermediate]` and `down` has shape `[expertIntermediate, hidden]`.
        public let experts: [ExpertWeights]
        /// Optional always-on shared expert + scalar sigmoid gate (`[hidden, 1]` or `[hidden]`).
        public let sharedExpert: SharedExpertWeights?
        /// Optional per-expert output scale vector (`[expertCount]`, e.g. Gemma 4 `per_expert_scale`).
        public let perExpertScale: [Float]?

        public init(
            router: TensorView,
            experts: [ExpertWeights],
            sharedExpert: SharedExpertWeights? = nil,
            perExpertScale: [Float]? = nil
        ) {
            self.router = router
            self.experts = experts
            self.sharedExpert = sharedExpert
            self.perExpertScale = perExpertScale
        }
    }

    public struct ExpertWeights: Sendable {
        public let gate: TensorView
        public let up: TensorView
        public let down: TensorView

        public init(gate: TensorView, up: TensorView, down: TensorView) {
            self.gate = gate
            self.up = up
            self.down = down
        }
    }

    public struct SharedExpertWeights: Sendable {
        public let expert: ExpertWeights
        /// Optional scalar sigmoid gate (`nil` for ungated parallel dense FFN, e.g. Gemma 4 26B-A4B).
        public let gate: TensorView?

        public init(expert: ExpertWeights, gate: TensorView? = nil) {
            self.expert = expert
            self.gate = gate
        }
    }

    /// Evaluates one MoE feed-forward block for `input` (`[hidden, tokens]`, fp32) through `dispatcher`.
    /// Only the `topK` selected experts per token (plus `sharedExpert` if present) are dispatched.
    /// Weight descriptors for one MoE layer whose experts stream on demand from a `TieredExpertBank`.
    public struct TieredLayerWeights: Sendable {
        public let layerIndex: Int
        public let router: TensorView
        public let expertCount: Int
        public let expertBank: TieredExpertBank
        public let sharedExpert: SharedExpertWeights?
        public let perExpertScale: [Float]?

        public init(
            layerIndex: Int, router: TensorView, expertCount: Int, expertBank: TieredExpertBank,
            sharedExpert: SharedExpertWeights? = nil, perExpertScale: [Float]? = nil
        ) {
            self.layerIndex = layerIndex
            self.router = router
            self.expertCount = expertCount
            self.expertBank = expertBank
            self.sharedExpert = sharedExpert
            self.perExpertScale = perExpertScale
        }
    }

    private struct ForwardConfig {
        let router: TensorView
        let expertCount: Int
        let sharedExpert: SharedExpertWeights?
        let perExpertScale: [Float]?
        let topK: Int
        let activation: ActivationFunction
    }

    public static func forward(
        input: TensorView,
        weights: LayerWeights,
        topK: Int,
        activation: ActivationFunction = .silu,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> MutableTensor {
        let config = ForwardConfig(
            router: weights.router, expertCount: weights.experts.count,
            sharedExpert: weights.sharedExpert, perExpertScale: weights.perExpertScale,
            topK: topK, activation: activation)
        return try forwardImpl(input: input, config: config, dispatcher: dispatcher) { weights.experts[$0] }
    }

    /// Evaluates one MoE feed-forward block backed by a `TieredExpertBank` (`F_NOCACHE` direct-I/O + LRU hot bank),
    /// loading only the `topK` active experts per token on demand.
    public static func forward(
        input: TensorView,
        weights: TieredLayerWeights,
        topK: Int,
        activation: ActivationFunction = .silu,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> MutableTensor {
        let config = ForwardConfig(
            router: weights.router, expertCount: weights.expertCount,
            sharedExpert: weights.sharedExpert, perExpertScale: weights.perExpertScale,
            topK: topK, activation: activation)
        return try forwardImpl(
            input: input,
            config: config,
            dispatcher: dispatcher,
            onSelectedExperts: { selected in
                weights.expertBank.prefetchExperts(layer: weights.layerIndex + 1, experts: selected)
            },
            resolveExpert: { index throws(EngineError) in
                try weights.expertBank.expert(layer: weights.layerIndex, index: index)
            })
    }

    private static func forwardImpl(
        input: TensorView,
        config: ForwardConfig,
        dispatcher: BackendDispatcher,
        onSelectedExperts: (([Int]) -> Void)? = nil,
        resolveExpert: (Int) throws(EngineError) -> ExpertWeights
    ) throws(EngineError) -> MutableTensor {
        let (router, expertCount, sharedExpert, perExpertScale, topK, activation) = (
            config.router, config.expertCount, config.sharedExpert, config.perExpertScale,
            config.topK, config.activation
        )
        guard expertCount > 0, topK >= 1, topK <= expertCount else {
            throw EngineError.invalidShape(dimensions: [expertCount, topK])
        }
        guard input.shape.dimensions.count == 2 else {
            throw EngineError.invalidShape(dimensions: input.shape.dimensions)
        }
        let hidden = input.shape.dimensions[0]
        let tokens = input.shape.dimensions[1]
        guard tokens > 0 else {
            return MutableTensor(dataType: .float32, shape: input.shape)
        }

        // 1. Router logits: [expertCount, tokens]
        let routerLogits = try project(input, weights: router, dispatcher: dispatcher)
        let logitValues = try routerLogits.toFloat32Array()
        guard logitValues.count == tokens * expertCount else {
            throw EngineError.shapeMismatch(
                expected: [expertCount, tokens], actual: routerLogits.shape.dimensions)
        }

        // 2. Output accumulator initialized to zero
        var output = MutableTensor(dataType: .float32, shape: input.shape)

        // 3. Per-token sparse expert evaluation (only selected `topK` experts touch the backend)
        for token in 0 ..< tokens {
            let tokenView = try input.rows(token ..< (token + 1))
            let rowStart = token * expertCount
            let rowSlice = Array(logitValues[rowStart ..< (rowStart + expertCount)])
            let selection = try rowSlice.withUnsafeBufferPointer { (buf) throws(EngineError) -> MoERoutingSelection in
                try QwenMoERouting.route(logits: unsafe Span(_unsafeElements: buf), topK: topK)
            }
            onSelectedExperts?(selection.experts)

            var tokenAccum = [Float](repeating: 0, count: hidden)
            for (expertIndex, weight) in zip(selection.experts, selection.weights) {
                let expertOut = try evaluateExpert(
                    tokenView,
                    expert: try resolveExpert(expertIndex),
                    activation: activation,
                    dispatcher: dispatcher
                )
                let effectiveWeight =
                    weight
                    * (perExpertScale.flatMap { expertIndex < $0.count ? $0[expertIndex] : nil } ?? 1.0)
                let values = try expertOut.toFloat32Array()
                for d in 0 ..< hidden {
                    tokenAccum[d] += effectiveWeight * values[d]
                }
            }

            // 4. Optional always-on shared expert (gated by sigmoid scalar or ungated)
            if let shared = sharedExpert {
                let sharedOut = try evaluateExpert(
                    tokenView,
                    expert: shared.expert,
                    activation: activation,
                    dispatcher: dispatcher
                )
                let gateScalar: Float = try computeOptionalSharedGate(
                    tokenView, gate: shared.gate, dispatcher: dispatcher)
                let sharedValues = try sharedOut.toFloat32Array()
                for d in 0 ..< hidden {
                    tokenAccum[d] += gateScalar * sharedValues[d]
                }
            }

            output.withMutableSpan(of: Float.self) { dest in
                let base = token * hidden
                for d in 0 ..< hidden {
                    dest[base + d] = tokenAccum[d]
                }
            }
        }
        return output
    }

    private static func evaluateExpert(
        _ tokenInput: TensorView,
        expert: ExpertWeights,
        activation: ActivationFunction,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> MutableTensor {
        let gateOut = try project(tokenInput, weights: expert.gate, dispatcher: dispatcher)
        let upOut = try project(tokenInput, weights: expert.up, dispatcher: dispatcher)

        let actRequest = try ActivationRequest(
            input: try upOut.view(named: "moe.up"),
            gate: try gateOut.view(named: "moe.gate"),
            kind: activation
        )
        var activated = MutableTensor(dataType: .float32, shape: gateOut.shape)
        try dispatcher.backend(for: actRequest.descriptor).activation(actRequest, into: &activated)

        return try project(try activated.view(named: "moe.act"), weights: expert.down, dispatcher: dispatcher)
    }

    private static func project(
        _ input: TensorView,
        weights: TensorView,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> MutableTensor {
        let req = try MatrixMultiplyRequest(input: input, weights: weights)
        let backend = try dispatcher.backend(for: req.descriptor)
        var out = MutableTensor(dataType: .float32, shape: req.outputShape)
        try backend.matrixMultiply(req, into: &out)
        return out
    }

    /// `sigmoid(dot(gate, x))` in fp32 (`1 / (1 + exp(-z))`).
    private static func computeSharedGate(
        _ tokenInput: TensorView,
        gate: TensorView,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> Float {
        let gateView: TensorView
        if gate.shape.rank == 1 {
            let desc2D = try TensorDescriptor(
                name: gate.descriptor.name,
                shape: try TensorShape([gate.shape.dimensions[0], 1]),
                quantisation: gate.quantisation, dataOffset: gate.descriptor.dataOffset)
            gateView = try TensorView(
                descriptor: desc2D, bytes: gate.bytes, scales: gate.scales, biases: gate.biases)
        } else {
            gateView = gate
        }
        let values = try project(tokenInput, weights: gateView, dispatcher: dispatcher).toFloat32Array()
        guard values.count == 1 else {
            throw EngineError.shapeMismatch(expected: [1], actual: [values.count])
        }
        let z = values[0]
        return 1 / (1 + exp(-z))
    }

    private static func computeOptionalSharedGate(
        _ tokenInput: TensorView,
        gate: TensorView?,
        dispatcher: BackendDispatcher
    ) throws(EngineError) -> Float {
        guard let gate else { return 1.0 }
        return try computeSharedGate(tokenInput, gate: gate, dispatcher: dispatcher)
    }
}
