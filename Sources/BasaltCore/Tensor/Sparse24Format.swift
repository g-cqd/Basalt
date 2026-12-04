/// **2:4 Structured Sparse Packing & Register-Expanded GEMV (`metalSPARSE`, arXiv:2611.14545, Oct 2026)**.
///
/// Breaks past the physical unified-RAM bandwidth ceiling on Apple Silicon (e.g. 92.8 GB/s on M3) by
/// storing 50%-pruned weights in **2:4 semi-structured form** (every block of 4 weights keeps the 2
/// largest-magnitude entries plus a 4-bit position nibble: `2 × 2 B + 0.5 B = 4.5 B` vs `8 B` FP16, or
/// `2 × 1 B + 0.5 B = 2.5 B` vs `4 B` INT8 — up to **1.78× effective DRAM throughput**!).
///
/// On Metal (`sparse24_gemv_f16`), each simdgroup streams the packed values + 4-bit index masks from
/// DRAM and expands the 2 non-zero indices into registers via bit-shift lookup (`idx0 = nibble & 3`,
/// `idx1 = (nibble >> 2) & 3`) with zero dense zero-padding reads.
public enum Sparse24Format {
    /// Packed 2:4 sparse matrix with `[rows, cols]` logical shape (`cols` must be a multiple of 4).
    public struct Matrix: Sendable, Equatable {
        public let rows: Int
        public let columns: Int
        /// Two non-zero FP16 values per 4-element group (`rows * (columns / 2)` elements).
        public let values: [Float16]
        /// Two 2-bit column-within-4 indices per group, packed two groups per byte (`rows * (columns / 8)` bytes,
        /// or `rows * ((columns / 4 + 1) / 2)` when `columns % 8 != 0`).
        public let metadata: [UInt8]

        public var compressedByteCount: Int {
            values.count * MemoryLayout<Float16>.stride + metadata.count
        }
    }

    /// Prunes a dense row-major `[rows, columns]` FP32 matrix to 2:4 structured sparsity (keeping the 2
    /// largest-magnitude entries in every 4-element group in ascending index order).
    public static func pack(_ dense: [Float], rows: Int, columns: Int) throws(EngineError) -> Matrix {
        guard rows > 0, columns > 0, columns % 4 == 0, dense.count == rows * columns else {
            throw EngineError.invalidShape(dimensions: [rows, columns, dense.count])
        }
        let groupsPerRow = columns / 4
        let metaBytesPerRow = (groupsPerRow + 1) / 2
        var values = [Float16](repeating: 0, count: rows * groupsPerRow * 2)
        var metadata = [UInt8](repeating: 0, count: rows * metaBytesPerRow)

        for r in 0 ..< rows {
            let rowBase = r * columns
            let valRowBase = r * groupsPerRow * 2
            let metaRowBase = r * metaBytesPerRow
            for g in 0 ..< groupsPerRow {
                let gBase = rowBase + g * 4
                // Pick the 2 largest-magnitude indices in [0, 1, 2, 3], preserving ascending order.
                var best0 = 0
                var best1 = 1
                var mag0 = abs(dense[gBase])
                var mag1 = abs(dense[gBase + 1])
                if mag1 > mag0 {
                    swap(&best0, &best1)
                    swap(&mag0, &mag1)
                }
                for j in 2 ..< 4 {
                    let m = abs(dense[gBase + j])
                    if m > mag0 {
                        best1 = best0
                        mag1 = mag0
                        best0 = j
                        mag0 = m
                    } else if m > mag1 {
                        best1 = j
                        mag1 = m
                    }
                }
                let lo = Swift.min(best0, best1)
                let hi = Swift.max(best0, best1)
                values[valRowBase + g * 2] = Float16(dense[gBase + lo])
                values[valRowBase + g * 2 + 1] = Float16(dense[gBase + hi])
                let nibble = UInt8((lo & 0x3) | ((hi & 0x3) << 2))
                let byteIdx = metaRowBase + (g >> 1)
                if (g & 1) == 0 {
                    metadata[byteIdx] |= nibble
                } else {
                    metadata[byteIdx] |= (nibble << 4)
                }
            }
        }
        return Matrix(rows: rows, columns: columns, values: values, metadata: metadata)
    }

    /// Host reference `y = W_2:4 · x` (register-expansion algorithm mirrored identically on Metal GPU).
    public static func gemv(_ matrix: Matrix, vector: [Float]) throws(EngineError) -> [Float] {
        guard vector.count == matrix.columns else {
            throw EngineError.shapeMismatch(expected: [matrix.columns], actual: [vector.count])
        }
        let groupsPerRow = matrix.columns / 4
        let metaBytesPerRow = (groupsPerRow + 1) / 2
        var out = [Float](repeating: 0, count: matrix.rows)
        for r in 0 ..< matrix.rows {
            let valRowBase = r * groupsPerRow * 2
            let metaRowBase = r * metaBytesPerRow
            var acc: Float = 0
            for g in 0 ..< groupsPerRow {
                let byte = matrix.metadata[metaRowBase + (g >> 1)]
                let nibble = (g & 1) == 0 ? (byte & 0x0F) : (byte >> 4)
                let idx0 = Int(nibble & 0x3)
                let idx1 = Int((nibble >> 2) & 0x3)
                let v0 = Float(matrix.values[valRowBase + g * 2])
                let v1 = Float(matrix.values[valRowBase + g * 2 + 1])
                let xBase = g * 4
                acc += v0 * vector[xBase + idx0] + v1 * vector[xBase + idx1]
            }
            out[r] = acc
        }
        return out
    }
}
