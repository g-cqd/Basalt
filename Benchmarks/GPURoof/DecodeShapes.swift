/// The decode-step experiment: a whole model's GEMVs, over weight bytes that
/// are never in cache, under three barrier regimes, against a bare read of the
/// same bytes at the same grid.
///
/// **Why the shapes are laid out afresh.** Timing one projection in a loop
/// measures the system level cache, not DRAM: a 186 KB Q4_K matrix read thirty
/// times reports 180 GB/s because twenty-nine of the reads never leave the SLC.
/// A decode step reads every weight in the model exactly once, so the only
/// honest emulation of it is to walk a buffer larger than the cache, dispatch
/// by dispatch, exactly as the region does.
import Foundation
import Metal

struct Projection {
    let rows: Int
    let columns: Int
    let packing: Packing
}

struct ModelShape {
    let name: String
    /// One transformer block's projections, in graph order.
    let block: [Projection]
    let layers: Int
    /// The output head, streamed once per token.
    let head: Projection

    var dispatches: [Projection] {
        var all: [Projection] = []
        for _ in 0..<layers { all.append(contentsOf: block) }
        all.append(head)
        return all
    }

    var streamedBytes: Int {
        dispatches.reduce(0) { $0 + $1.rows * $1.packing.rowStride(k: $1.columns) }
    }
}

func smolLM2(_ p: Packing, head: Packing) -> ModelShape {
    ModelShape(
        name: "SmolLM2-135M \(p.name)",
        block: [
            Projection(rows: 576, columns: 576, packing: p),   // q
            Projection(rows: 192, columns: 576, packing: p),   // k
            Projection(rows: 192, columns: 576, packing: p),   // v
            Projection(rows: 576, columns: 576, packing: p),   // o
            Projection(rows: 1536, columns: 576, packing: p),  // gate
            Projection(rows: 1536, columns: 576, packing: p),  // up
            Projection(rows: 576, columns: 1536, packing: p),  // down
        ],
        layers: 30,
        head: Projection(rows: 49152, columns: 576, packing: head))
}

func qwen25(_ p: Packing) -> ModelShape {
    ModelShape(
        name: "Qwen2.5-0.5B \(p.name)",
        block: [
            Projection(rows: 896, columns: 896, packing: p),
            Projection(rows: 128, columns: 896, packing: p),
            Projection(rows: 128, columns: 896, packing: p),
            Projection(rows: 896, columns: 896, packing: p),
            Projection(rows: 4864, columns: 896, packing: p),
            Projection(rows: 4864, columns: 896, packing: p),
            Projection(rows: 896, columns: 4864, packing: p),
        ],
        layers: 24,
        head: Projection(rows: 151936, columns: 896, packing: p))
}
