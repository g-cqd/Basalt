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
        public let scalarGate: String?
    }

    public let router: String
    public let experts: ExpertsStorage
    public let shared: SharedNames?
    /// Optional per-expert output scale vector (e.g. Gemma 4 26B-A4B `ffn_exp_probs_b` / `per_expert_scale`).
    public let perExpertScale: String?

    private static func resolveShared(
        triplets: [(String, String, String)],
        scalarGate: String,
        in weights: ModelWeights
    ) -> SharedNames? {
        for (g, u, d) in triplets where weights.contains(g) && weights.contains(u) && weights.contains(d) {
            return SharedNames(
                gate: g, up: u, down: d,
                scalarGate: weights.contains(scalarGate) ? scalarGate : nil)
        }
        return nil
    }

    private static func triplet(_ prefix: String, _ suffix: String) -> (String, String, String) {
        ("\(prefix)gate\(suffix)", "\(prefix)up\(suffix)", "\(prefix)down\(suffix)")
    }

    private struct NamingSpec {
        let routers: [String]
        let stacked: (gate: String, up: String, down: String)
        let sharedTriplets: [(String, String, String)]
        let scalarGate: String
        let scaleName: String
        let perExpertPrefixes: [String]

        init(
            base: String,
            routers: [String],
            stacked: (String, String),
            shared: [(String, String)],
            scalarGate: String,
            scaleName: String,
            perExpert: [String] = []
        ) {
            self.routers = routers.map { "\(base).\($0)" }
            self.stacked = MoELayerTensorNames.triplet("\(base).\(stacked.0)", stacked.1)
            self.sharedTriplets = shared.map { MoELayerTensorNames.triplet("\(base).\($0.0)", $0.1) }
            self.scalarGate = "\(base).\(scalarGate)"
            self.scaleName = "\(base).\(scaleName)"
            self.perExpertPrefixes = perExpert.map { "\(base).\($0)" }
        }
    }

    public static func resolve(layer index: Int, in weights: ModelWeights) -> MoELayerTensorNames? {
        let conventions: [NamingSpec] = [
            NamingSpec(
                base: "blk.\(index)",
                routers: ["ffn_gate_inp.weight"],
                stacked: ("ffn_", "_exps.weight"),
                shared: [("ffn_", "_shexp.weight"), ("ffn_", ".weight")],
                scalarGate: "ffn_gate_inp_shexp.weight",
                scaleName: "ffn_exp_scale.weight"),
            NamingSpec(
                base: "model.layers.\(index)",
                routers: ["mlp.gate.weight", "router.proj.weight"],
                stacked: ("mlp.switch_mlp.", "_proj.weight"),
                shared: [("mlp.shared_expert.", "_proj.weight"), ("mlp.", "_proj.weight")],
                scalarGate: "mlp.shared_expert_gate.weight",
                scaleName: "router.per_expert_scale",
                perExpert: ["experts", "mlp.experts"])
        ]
        for spec in conventions {
            if let found = resolve(spec: spec, in: weights) { return found }
        }
        return nil
    }

    private static func resolve(spec: NamingSpec, in weights: ModelWeights) -> MoELayerTensorNames? {
        guard let router = spec.routers.first(where: weights.contains) else { return nil }
        let shared = resolveShared(triplets: spec.sharedTriplets, scalarGate: spec.scalarGate, in: weights)
        let scale = weights.contains(spec.scaleName) ? spec.scaleName : nil
        let s = spec.stacked
        if weights.contains(s.gate), weights.contains(s.up), weights.contains(s.down) {
            return MoELayerTensorNames(
                router: router, experts: .stacked(gate: s.gate, up: s.up, down: s.down),
                shared: shared, perExpertScale: scale)
        }
        for prefix in spec.perExpertPrefixes where weights.contains("\(prefix).0.gate_proj.weight") {
            var count = 0
            while weights.contains("\(prefix).\(count).gate_proj.weight") { count += 1 }
            return MoELayerTensorNames(
                router: router, experts: .perExpert(prefix: prefix, count: count),
                shared: shared, perExpertScale: scale)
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
            list += [shared.gate, shared.up, shared.down]
            if let sg = shared.scalarGate { list.append(sg) }
        }
        if let perExpertScale { list.append(perExpertScale) }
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
            let sgView: TensorView? =
                if let scalarGate = shared.scalarGate {
                    try weights.view(of: scalarGate)
                } else {
                    nil
                }
            sharedWeights = QwenMoEFeedForward.SharedExpertWeights(expert: exp, gate: sgView)
        } else {
            sharedWeights = nil
        }
        let expScale: [Float]? =
            if let name = perExpertScale {
                try weights.view(of: name).materialisedFloat32()
            } else {
                nil
            }
        return QwenMoEFeedForward.LayerWeights(
            router: routerView, experts: expertViews, sharedExpert: sharedWeights,
            perExpertScale: expScale)
    }
}
