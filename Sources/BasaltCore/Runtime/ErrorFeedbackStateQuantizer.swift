import func Foundation.round

/// **Joint Recurrent-State Quantization with Error Feedback** (arXiv:2611.38968, Nov 2026) for
/// hybrid linear-attention LLMs such as **Qwen3.5 Gated DeltaNet** (`Ornith-1.5-9B`, `Qwen3.5-4B`).
///
/// Key finding of arXiv:2611.38968:
/// - Naive 8-bit quantization of the DeltaNet recurrent state matrix $S \in \mathbb{R}^{d_k \times d_v}$
///   catastrophically degrades reasoning accuracy (GSM8K `0.600 → 0.345`) because quantization error
///   compounds multiplicatively across recurrent decay steps $S_t = g_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^\top k_t)^\top$.
/// - Maintaining a per-channel error-feedback accumulator $E_t$ (first-order Sigma-Delta noise shaping:
///   quantize $S_t + E_{t-1}$, update $E_t = (S_t + E_{t-1}) - \hat{S}_t$) makes **8-bit state
///   quantization virtually lossless** (<0.01 nat) at **25% of FP32 / 50% of FP16 state memory**!
public struct ErrorFeedbackStateQuantizer: Sendable, Equatable {
    public let rows: Int
    public let columns: Int
    public let bits: Int
    /// Symmetric quantization max integer (`127` for 8-bit, `31` for 6-bit).
    public let maxCode: Float
    /// Persistent error-feedback buffer (`rows * columns`) carrying residual rounding error across steps.
    public private(set) var errorFeedback: [Float]

    public struct QuantizedState: Sendable, Equatable {
        /// Symmetric per-row scale (`rows` floats).
        public let rowScales: [Float]
        /// Signed quantized integer entries (`rows * columns` `Int8` values in `[-maxCode, +maxCode]`).
        public let codes: [Int8]
    }

    public init(rows: Int, columns: Int, bits: Int = 8) throws(EngineError) {
        guard rows > 0, columns > 0 else {
            throw EngineError.invalidShape(dimensions: [rows, columns])
        }
        guard bits == 8 || bits == 6 else {
            throw EngineError.unsupportedQuantisation(
                "ErrorFeedbackStateQuantizer supports 8-bit or 6-bit, not \(bits)")
        }
        self.rows = rows
        self.columns = columns
        self.bits = bits
        self.maxCode = Float((1 << (bits - 1)) - 1)
        self.errorFeedback = [Float](repeating: 0, count: rows * columns)
    }

    public mutating func reset() {
        for i in 0 ..< errorFeedback.count { errorFeedback[i] = 0 }
    }

    /// Quantizes `state` (`rows * columns` FP32) with first-order error feedback, updating `errorFeedback` in place.
    public mutating func quantize(_ state: [Float]) throws(EngineError) -> QuantizedState {
        let count = rows * columns
        guard state.count == count else {
            throw EngineError.shapeMismatch(expected: [count], actual: [state.count])
        }
        var rowScales = [Float](repeating: 0, count: rows)
        var codes = [Int8](repeating: 0, count: count)
        for r in 0 ..< rows {
            let base = r * columns
            var peak: Float = 0
            for c in 0 ..< columns {
                let compensated = state[base + c] + errorFeedback[base + c]
                let mag = abs(compensated)
                if mag > peak { peak = mag }
            }
            let scale = peak > 1e-12 ? (peak / maxCode) : 0
            let invScale = scale > 0 ? (1.0 / scale) : 0
            rowScales[r] = scale
            for c in 0 ..< columns {
                let idx = base + c
                let compensated = state[idx] + errorFeedback[idx]
                let clamped = Swift.max(-maxCode, Swift.min(maxCode, round(compensated * invScale)))
                let q = Int8(clamped)
                codes[idx] = q
                let reconstructed = Float(q) * scale
                // Retain residual quantization error for next step (bounded to prevent windup).
                errorFeedback[idx] = compensated - reconstructed
            }
        }
        return QuantizedState(rowScales: rowScales, codes: codes)
    }

    /// Dequantizes `quantized` back into a dense `[rows * columns]` FP32 matrix.
    public func dequantize(_ quantized: QuantizedState) throws(EngineError) -> [Float] {
        let count = rows * columns
        guard quantized.rowScales.count == rows, quantized.codes.count == count else {
            throw EngineError.shapeMismatch(
                expected: [rows, count], actual: [quantized.rowScales.count, quantized.codes.count])
        }
        var out = [Float](repeating: 0, count: count)
        for r in 0 ..< rows {
            let base = r * columns
            let scale = quantized.rowScales[r]
            for c in 0 ..< columns {
                out[base + c] = Float(quantized.codes[base + c]) * scale
            }
        }
        return out
    }
}
