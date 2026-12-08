/// Qwen 3.5's linear-attention projections, as llama.cpp's converter has written them since early 2026: one
/// `attn_qkv_gate` holding `attn_qkv`'s rows then `attn_gate`'s, and one `ssm_beta_alpha` holding `ssm_beta`'s then
/// `ssm_alpha`'s (checked against an export with them apart: the fused rows are the separate rows, in that order). A
/// quantised tensor's rows are contiguous, so each part is a byte range of the fused tensor, offered under the separate
/// name without a copy; the runtime reads the layout it already knows. The split points come from the file: the
/// convolution has one channel per `attn_qkv` row, and beta and alpha have one row per value head each.
extension ModelWeights {
    static func splittingFusedProjections(_ placements: [TensorPlacement]) -> [TensorPlacement] {
        let byName = Dictionary(placements.map { ($0.descriptor.name, $0) }, uniquingKeysWith: { first, _ in first })
        var derived: [TensorPlacement] = []
        for placement in placements where placement.planes == nil {
            let name = placement.descriptor.name
            if let prefix = prefix(of: name, ending: "attn_qkv_gate.weight"), byName[prefix + "attn_qkv.weight"] == nil,
                let convolution = byName[prefix + "ssm_conv1d.weight"]?.descriptor.shape.dimensions,
                convolution.count == 2
            {
                derived += rows(
                    of: placement, splitAt: convolution[1], into: prefix + "attn_qkv.weight",
                    prefix + "attn_gate.weight")
            } else if let prefix = prefix(of: name, ending: "ssm_beta_alpha.weight"),
                byName[prefix + "ssm_beta.weight"] == nil, placement.descriptor.shape.dimensions.count == 2
            {
                let rows = placement.descriptor.shape.dimensions[1]
                guard rows % 2 == 0 else { continue }
                derived += Self.rows(
                    of: placement, splitAt: rows / 2, into: prefix + "ssm_beta.weight", prefix + "ssm_alpha.weight")
            }
        }
        return derived
    }

    private static func prefix(of name: String, ending suffix: String) -> String? {
        name.hasSuffix(suffix) ? String(name.dropLast(suffix.count)) : nil
    }

    /// Rows `0 ..< split` under `first`, the rest under `second`; nothing when the split does not fall inside the tensor or
    /// a row is not a whole number of blocks.
    private static func rows(
        of placement: TensorPlacement, splitAt split: Int, into first: String, _ second: String
    ) -> [TensorPlacement] {
        let descriptor = placement.descriptor
        let dimensions = descriptor.shape.dimensions
        guard dimensions.count == 2, split > 0, split < dimensions[1],
            let rowBytes = try? descriptor.quantisation.byteCount(forElements: dimensions[0]),
            rowBytes * dimensions[1] == descriptor.byteCount
        else { return [] }
        func part(_ name: String, rows: Range<Int>) -> TensorPlacement? {
            guard let shape = try? TensorShape([dimensions[0], rows.count]),
                let part = try? TensorDescriptor(
                    name: name, shape: shape, quantisation: descriptor.quantisation,
                    dataOffset: descriptor.dataOffset + rows.lowerBound * rowBytes)
            else { return nil }
            return TensorPlacement(descriptor: part, file: placement.file, baseOffset: placement.baseOffset)
        }
        return [part(first, rows: 0 ..< split), part(second, rows: split ..< dimensions[1])].compactMap(\.self)
    }
}
