import Foundation

/// Lowers stacked-3D sparse MoE feed-forward sub-blocks (`qwen3moe`, `qwen35moe`, `gemma4` MoE) into
/// compiled GPU graph operations (`moeRouter` -> `moeGatherMatmul` -> activation -> `moeGatherMatmul`
/// -> `moeCombine` + optional always-on shared/parallel dense FFN).
extension TransformerBlockLowering {
    func emitMoEFeedForward(
        into builder: inout DecodeGraphBuilder, reading normalisedAgain: String,
        moe: MoELayerTensorNames, of weights: ModelWeights
    ) throws(EngineError) -> String {
        guard case .stacked(let gateName, let upName, let downName) = moe.experts,
            let topK = architecture.sparsity?.activeExpertCount, (1 ... 16).contains(topK)
        else {
            throw EngineError.unsupportedArchitecture(
                feature: "mixture-of-experts routing in a compiled region",
                detail:
                    "block \(index) requires stacked 3D expert weights and 1 <= topK <= 16 for compiled GPU MoE"
            )
        }
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        let gateView = try weights.view(of: gateName)
        guard gateView.shape.dimensions.count == 3 else {
            throw EngineError.invalidShape(dimensions: gateView.shape.dimensions)
        }
        let (expertFFN, expertCount, pairs) = (
            gateView.shape.dimensions[1], gateView.shape.dimensions[2], tokens * topK
        )

        let routerLogits = try project(
            &builder, normalisedAgain, by: (moe.router, nil), named: local("moe_logits"),
            width: expertCount, of: weights)
        var routeInputs = [routerLogits]
        if let scaleName = moe.perExpertScale {
            routeInputs.append(builder.constant(try weights.view(of: scaleName)))
        }
        let route = try builder.emit(
            .moeRouter, routeInputs, named: local("moe_route"),
            shape: [2 * topK, tokens], attributes: GraphAttributes(topK: topK))

        let gateUp = try [(gateView, "moe_gate"), (try weights.view(of: upName), "moe_up")]
            .map {
                (item) throws(EngineError) -> String in
                try emitGather(
                    &builder,
                    GatherSpec(
                        input: normalisedAgain, weights: item.0, route: route,
                        tag: item.1, outRows: expertFFN, pairs: pairs, topK: topK, perPair: false))
            }
        let expAct = try builder.emit(
            Self.activation(architecture.activation), [gateUp[0]], named: local("moe_act"),
            shape: [expertFFN, pairs])
        let expGated = try builder.emit(
            .multiply, [expAct, gateUp[1]], named: local("moe_gated"), shape: [expertFFN, pairs])
        let expDown = try emitGather(
            &builder,
            GatherSpec(
                input: expGated, weights: try weights.view(of: downName), route: route,
                tag: "moe_down", outRows: width, pairs: pairs, topK: topK, perPair: true))
        var combined = try builder.emit(
            .moeCombine, [expDown, route], named: local("moe_combined"),
            shape: [width, tokens], attributes: GraphAttributes(topK: topK))

        if let shared = moe.shared {
            combined = try emitSharedExpert(
                into: &builder, reading: normalisedAgain, addingTo: combined,
                shared: shared, of: weights)
        }
        return combined
    }

    private struct GatherSpec {
        let input: String
        let weights: TensorView
        let route: String
        let tag: String
        let outRows: Int
        let pairs: Int
        let topK: Int
        let perPair: Bool
    }

    private func emitGather(
        _ builder: inout DecodeGraphBuilder, _ spec: GatherSpec
    ) throws(EngineError) -> String {
        try builder.emit(
            .moeGatherMatmul, [spec.input, builder.constant(spec.weights), spec.route],
            named: local(spec.tag), shape: [spec.outRows, spec.pairs],
            attributes: GraphAttributes(topK: spec.topK, inputIsPerPair: spec.perPair))
    }

    private func emitSharedExpert(
        into builder: inout DecodeGraphBuilder,
        reading normalisedAgain: String,
        addingTo combined: String,
        shared: MoELayerTensorNames.SharedNames,
        of weights: ModelWeights
    ) throws(EngineError) -> String {
        // @dl:accept -- standard gated SwiGLU/GeGLU FFN branch for always-on MoE shared expert
        let width = architecture.embeddingDimension
        let tokens = builder.tokenCount
        let sharedFFN = try weights.view(of: shared.gate).shape.dimensions.dropFirst().reduce(1, *)
        let gateAndUp = try [(shared.gate, "shexp_gate"), (shared.up, "shexp_up")]
            .map {
                (pair) throws(EngineError) -> String in
                try project(
                    &builder, normalisedAgain, by: (pair.0, nil), named: local(pair.1),
                    width: sharedFFN, of: weights)
            }
        let sGated = try emitGate(
            &builder, activating: gateAndUp[0], by: Self.activation(architecture.activation),
            times: gateAndUp[1], named: ("shexp_act", "shexp_gated"), width: sharedFFN)
        var sDown = try project(
            &builder, sGated, by: (shared.down, nil), named: local("shexp_down"),
            width: width, of: weights)
        if let scalarGate = shared.scalarGate {
            let sgLogit = try project(
                &builder, normalisedAgain, by: (scalarGate, nil), named: local("shexp_sg_in"),
                width: 1, of: weights)
            let sgSig = try builder.emit(
                .sigmoid, [sgLogit], named: local("shexp_sg"), shape: [1, tokens])
            sDown = try builder.emit(
                .multiply, [sDown, sgSig], named: local("shexp_scaled"),
                shape: [width, tokens], attributes: GraphAttributes(rowLength: width))
        }
        return try builder.emit(
            .add, [combined, sDown], named: local("moe_with_shared"), shape: [width, tokens])
    }
}
