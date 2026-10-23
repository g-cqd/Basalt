/// What the gated delta-net kernels can compute, stated once for the graph producer and the graph compiler.
///
/// `LinearAttentionGeometry` legally describes any positive tap count and key width; the kernels hold a short filter in
/// registers and a key row in one float4 a lane. A graph can reach a compiler without passing through the lowering that
/// knows this, so each end checks the same figures, from here.
public enum RecurrentKernelLimits {
    /// Taps of the causal convolution, the newest input included: two to eight, the width of the register window.
    public static let convolutionWidths = 2 ... 8

    /// A key head is at most this wide: one float4 a lane at 32 lanes.
    public static let maximumKeyHeadDimension = 128

    /// The reason `geometry` cannot be computed, or `nil` when it can.
    public static func refusal(of geometry: LinearAttentionGeometry) -> (feature: String, detail: String)? {
        guard convolutionWidths.contains(geometry.convolutionWidth) else {
            return (
                "a \(geometry.convolutionWidth)-tap convolution in a compiled region",
                "the kernel holds between \(convolutionWidths.lowerBound) and "
                    + "\(convolutionWidths.upperBound) taps in registers"
            )
        }
        guard geometry.keyHeadDimension % 4 == 0,
            geometry.keyHeadDimension <= maximumKeyHeadDimension
        else {
            return (
                "a key head of \(geometry.keyHeadDimension) elements in a compiled region",
                "the delta-rule kernel keeps a row of the state in registers as one float4 a lane: "
                    + "a positive multiple of four, at most \(maximumKeyHeadDimension)"
            )
        }
        return nil
    }
}
