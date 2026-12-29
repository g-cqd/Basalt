import Foundation

extension TieredExpertBank {
    /// Inspects every MoE layer in a single-file or multi-shard `ModelWeights` (GGUF stacked 3D `ffn_*_exps.weight`
    /// or 2D per-expert tensors) and builds an `F_NOCACHE` direct-I/O `TieredExpertBank` bounded to `budgetBytes`.
    /// Returns `nil` if the model has no MoE layers.
    public static func build(
        for weights: ModelWeights, budgetBytes: Int
    ) throws(EngineError) -> TieredExpertBank? {
        var locations: [ExpertKey: ExpertLocation] = [:]
        var shardPaths: [String] = []
        var shardIndexByPath: [String: Int] = [:]

        func shardIndex(for path: String) -> Int {
            if let existing = shardIndexByPath[path] { return existing }
            let next = shardPaths.count
            shardPaths.append(path)
            shardIndexByPath[path] = next
            return next
        }

        for layer in 0 ..< weights.architecture.layerCount {
            guard let moe = MoELayerTensorNames.resolve(layer: layer, in: weights) else { continue }
            switch moe.experts {
                case .stacked(let gName, let uName, let dName):
                    guard let gLoc = weights.fileLocation(of: gName),
                        let uLoc = weights.fileLocation(of: uName),
                        let dLoc = weights.fileLocation(of: dName)
                    else { return nil }
                    let gShard = shardIndex(for: gLoc.path)
                    let uShard = shardIndex(for: uLoc.path)
                    let dShard = shardIndex(for: dLoc.path)
                    let gDims = gLoc.descriptor.shape.dimensions
                    let uDims = uLoc.descriptor.shape.dimensions
                    let dDims = dLoc.descriptor.shape.dimensions
                    guard gDims.count == 3, uDims.count == 3, dDims.count == 3,
                        gDims[2] == uDims[2], gDims[2] == dDims[2], gDims[2] > 0
                    else { continue }
                    let count = gDims[2]
                    let gSlice = gLoc.descriptor.byteCount / count
                    let uSlice = uLoc.descriptor.byteCount / count
                    let dSlice = dLoc.descriptor.byteCount / count
                    let g2Shape = try TensorShape([gDims[0], gDims[1]])
                    let u2Shape = try TensorShape([uDims[0], uDims[1]])
                    let d2Shape = try TensorShape([dDims[0], dDims[1]])
                    for e in 0 ..< count {
                        let gDesc = try TensorDescriptor(
                            name: "\(gName)[\(e)]", shape: g2Shape, quantisation: gLoc.descriptor.quantisation,
                            dataOffset: gLoc.fileOffset + e * gSlice)
                        let uDesc = try TensorDescriptor(
                            name: "\(uName)[\(e)]", shape: u2Shape, quantisation: uLoc.descriptor.quantisation,
                            dataOffset: uLoc.fileOffset + e * uSlice)
                        let dDesc = try TensorDescriptor(
                            name: "\(dName)[\(e)]", shape: d2Shape, quantisation: dLoc.descriptor.quantisation,
                            dataOffset: dLoc.fileOffset + e * dSlice)
                        locations[ExpertKey(layer: layer, expert: e)] = ExpertLocation(
                            gate: gDesc, up: uDesc, down: dDesc, baseOffset: 0,
                            gateShard: gShard, upShard: uShard, downShard: dShard)
                    }
                case .perExpert(let prefix, let count):
                    for e in 0 ..< count {
                        guard let gLoc = weights.fileLocation(of: "\(prefix).\(e).gate_proj.weight"),
                            let uLoc = weights.fileLocation(of: "\(prefix).\(e).up_proj.weight"),
                            let dLoc = weights.fileLocation(of: "\(prefix).\(e).down_proj.weight")
                        else { return nil }
                        let gShard = shardIndex(for: gLoc.path)
                        let uShard = shardIndex(for: uLoc.path)
                        let dShard = shardIndex(for: dLoc.path)
                        let gDesc = try TensorDescriptor(
                            name: gLoc.descriptor.name, shape: gLoc.descriptor.shape,
                            quantisation: gLoc.descriptor.quantisation, dataOffset: gLoc.fileOffset)
                        let uDesc = try TensorDescriptor(
                            name: uLoc.descriptor.name, shape: uLoc.descriptor.shape,
                            quantisation: uLoc.descriptor.quantisation, dataOffset: uLoc.fileOffset)
                        let dDesc = try TensorDescriptor(
                            name: dLoc.descriptor.name, shape: dLoc.descriptor.shape,
                            quantisation: dLoc.descriptor.quantisation, dataOffset: dLoc.fileOffset)
                        locations[ExpertKey(layer: layer, expert: e)] = ExpertLocation(
                            gate: gDesc, up: uDesc, down: dDesc, baseOffset: 0,
                            gateShard: gShard, upShard: uShard, downShard: dShard)
                    }
            }
        }
        guard !shardPaths.isEmpty, !locations.isEmpty else { return nil }
        return try TieredExpertBank(
            urls: shardPaths.map { URL(fileURLWithPath: $0) },
            locations: locations,
            budgetBytes: budgetBytes)
    }
}

extension MoELayerTensorNames {
    /// Builds `QwenMoEFeedForward.TieredLayerWeights` for `layerIndex`, reading only the tiny router & shared
    /// expert from `weights` and delegating all routed experts to `expertBank`.
    public func buildTieredWeights(
        from weights: ModelWeights, layerIndex: Int, expertBank: TieredExpertBank
    ) throws(EngineError) -> QwenMoEFeedForward.TieredLayerWeights {
        let routerView = try weights.view(of: router)
        let expertCount: Int
        switch experts {
            case .stacked(let gName, _, _):
                let dims = try weights.descriptor(of: gName).shape.dimensions
                guard dims.count == 3 else { throw EngineError.invalidShape(dimensions: dims) }
                expertCount = dims[2]
            case .perExpert(_, let count):
                expertCount = count
        }
        let sharedWeights: QwenMoEFeedForward.SharedExpertWeights?
        if let shared {
            let exp = QwenMoEFeedForward.ExpertWeights(
                gate: try weights.view(of: shared.gate),
                up: try weights.view(of: shared.up),
                down: try weights.view(of: shared.down))
            let sgView: TensorView?
            if let sgName = shared.scalarGate {
                sgView = try weights.view(of: sgName)
            } else {
                sgView = nil
            }
            sharedWeights = QwenMoEFeedForward.SharedExpertWeights(expert: exp, gate: sgView)
        } else {
            sharedWeights = nil
        }
        let scaleValues: [Float]?
        if let scaleName = perExpertScale {
            scaleValues = try weights.view(of: scaleName).materialisedFloat32()
        } else {
            scaleValues = nil
        }
        return QwenMoEFeedForward.TieredLayerWeights(
            layerIndex: layerIndex, router: routerView, expertCount: expertCount,
            expertBank: expertBank, sharedExpert: sharedWeights, perExpertScale: scaleValues)
    }
}
