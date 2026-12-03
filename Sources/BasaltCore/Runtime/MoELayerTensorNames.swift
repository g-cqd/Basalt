/// Resolves Qwen3 / Qwen3.5 sparse Mixture-of-Experts tensor names (`blk.i.ffn_gate_inp.weight` +
/// stacked 3D `ffn_*_exps.weight` or per-expert `mlp.experts.e.*` + optional shared expert) and
/// constructs lazy `QwenMoEFeedForward.LayerWeights` views without faulting inactive expert pages.
public struct MoELayerTensorNames: Sendable, Hashable {
    public enum ExpertsStorage: Sendable, Hashable {
        /// GGUF 3D stacked expert tensors (`[hidden, expertFFN, expertCount]`).
        case stacked(gate: String, up: String, down: String)
        /// Hugging Face / MLX per-expert 2D tensors (`model.layers.i.mlp.experts.e.{gate,up,down}_proj.weight`).
        case perExpert(prefix: String, count: Int)
    }

    public struct SharedNames: Sendable, Hashable {
        public let gate: String
        public let up: String
        public let down: String
        public let scalarGate: String
    }

    public let router: String
    public let experts: ExpertsStorage
    public let shared: SharedNames?

    private static func resolveShared(
        gate: String, up: String, down: String, scalarGate: String, in weights: ModelWeights
    ) -> SharedNames? {
        guard weights.contains(gate), weights.contains(up), weights.contains(down),
            weights.contains(scalarGate)
        else { return nil }
        return SharedNames(gate: gate, up: up, down: down, scalarGate: scalarGate)
    }

    public static func resolve(layer index: Int, in weights: ModelWeights) -> MoELayerTensorNames? {
        let ggufRouter = "blk.\(index).ffn_gate_inp.weight"
        if weights.contains(ggufRouter) {
            let g = "blk.\(index).ffn_gate_exps.weight"
            let u = "blk.\(index).ffn_up_exps.weight"
            let d = "blk.\(index).ffn_down_exps.weight"
            guard weights.contains(g), weights.contains(u), weights.contains(d) else { return nil }
            let shared = resolveShared(
                gate: "blk.\(index).ffn_gate_shexp.weight",
                up: "blk.\(index).ffn_up_shexp.weight",
                down: "blk.\(index).ffn_down_shexp.weight",
                scalarGate: "blk.\(index).ffn_gate_inp_shexp.weight",
                in: weights)
            return MoELayerTensorNames(
                router: ggufRouter,
                experts: .stacked(gate: g, up: u, down: d),
                shared: shared)
        }

        let hfRouter = "model.layers.\(index).mlp.gate.weight"
        if weights.contains(hfRouter) {
            let swGate = "model.layers.\(index).mlp.switch_mlp.gate_proj.weight"
            let swUp = "model.layers.\(index).mlp.switch_mlp.up_proj.weight"
            let swDown = "model.layers.\(index).mlp.switch_mlp.down_proj.weight"
            let shared = resolveShared(
                gate: "model.layers.\(index).mlp.shared_expert.gate_proj.weight",
                up: "model.layers.\(index).mlp.shared_expert.up_proj.weight",
                down: "model.layers.\(index).mlp.shared_expert.down_proj.weight",
                scalarGate: "model.layers.\(index).mlp.shared_expert_gate.weight",
                in: weights)
            if weights.contains(swGate), weights.contains(swUp), weights.contains(swDown) {
                return MoELayerTensorNames(
                    router: hfRouter,
                    experts: .stacked(gate: swGate, up: swUp, down: swDown),
                    shared: shared)
            }
            let prefix = "model.layers.\(index).mlp.experts"
            var count = 0
            while weights.contains("\(prefix).\(count).gate_proj.weight") { count += 1 }
            guard count > 0 else { return nil }
            return MoELayerTensorNames(
                router: hfRouter,
                experts: .perExpert(prefix: prefix, count: count),
                shared: shared)
        }
        return nil
    }

    public var required: [String] {
        var list = [router]
        switch experts {
            case .stacked(let g, let u, let d):
                list += [g, u, d]
            case .perExpert(let prefix, let count):
                for e in 0 ..< count {
                    list += [
                        "\(prefix).\(e).gate_proj.weight",
                        "\(prefix).\(e).up_proj.weight",
                        "\(prefix).\(e).down_proj.weight"
                    ]
                }
        }
        if let shared {
            list += [shared.gate, shared.up, shared.down, shared.scalarGate]
        }
        return list
    }

    public func buildWeights(from weights: ModelWeights) throws(EngineError) -> QwenMoEFeedForward.LayerWeights {
        let routerView = try weights.view(of: router)
        let expertViews: [QwenMoEFeedForward.ExpertWeights]
        switch experts {
            case .stacked(let gName, let uName, let dName):
                let g3 = try weights.view(of: gName)
                let u3 = try weights.view(of: uName)
                let d3 = try weights.view(of: dName)
                guard g3.shape.rank == 3, u3.shape.rank == 3, d3.shape.rank == 3,
                    let count = g3.shape.dimensions.last,
                    u3.shape.dimensions.last == count, d3.shape.dimensions.last == count
                else {
                    throw EngineError.invalidShape(dimensions: g3.shape.dimensions)
                }
                var list: [QwenMoEFeedForward.ExpertWeights] = []
                list.reserveCapacity(count)
                for e in 0 ..< count {
                    list.append(
                        QwenMoEFeedForward.ExpertWeights(
                            gate: try g3.expertSlice(e),
                            up: try u3.expertSlice(e),
                            down: try d3.expertSlice(e)))
                }
                expertViews = list
            case .perExpert(let prefix, let count):
                var list: [QwenMoEFeedForward.ExpertWeights] = []
                list.reserveCapacity(count)
                for e in 0 ..< count {
                    list.append(
                        QwenMoEFeedForward.ExpertWeights(
                            gate: try weights.view(of: "\(prefix).\(e).gate_proj.weight"),
                            up: try weights.view(of: "\(prefix).\(e).up_proj.weight"),
                            down: try weights.view(of: "\(prefix).\(e).down_proj.weight")))
                }
                expertViews = list
        }

        let sharedWeights: QwenMoEFeedForward.SharedExpertWeights?
        if let shared {
            let exp = QwenMoEFeedForward.ExpertWeights(
                gate: try weights.view(of: shared.gate),
                up: try weights.view(of: shared.up),
                down: try weights.view(of: shared.down))
            sharedWeights = QwenMoEFeedForward.SharedExpertWeights(
                expert: exp, gate: try weights.view(of: shared.scalarGate))
        } else {
            sharedWeights = nil
        }
        return QwenMoEFeedForward.LayerWeights(
            router: routerView, experts: expertViews, sharedExpert: sharedWeights)
    }
}
