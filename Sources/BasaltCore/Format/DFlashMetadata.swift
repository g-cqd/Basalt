/// Hyperparameters describing a DFlash / DFlash2 parallel speculative draft checkpoint
/// (`general.architecture == "dflash"`).
public struct DFlashMetadata: Sendable, Hashable {
    /// Block width including anchor token (e.g. `8` = 1 anchor + 7 parallel draft tokens).
    public let blockSize: Int
    /// Dynamic depthwise convolution kernel width (`2` for DFlash2, `0` for plain DFlash).
    public let convKernelSize: Int
    /// Channels sharing one dynamic convolution correction (`16` for DFlash2, `0` when unused).
    public let convGroupSize: Int
    /// Low-rank bilinear path selector dimension (`256` for DFlash2, `0` when unused).
    public let selectorRank: Int
    /// Number of candidate tokens scored per block position by the path selector (`16` for DFlash2).
    public let selectorTopK: Int
    /// Target model logical layer indices whose input hidden states (`t_layer_inp[id]`) condition DFlash.
    public let targetLayers: [Int]
    /// Mask token ID filling the noise slots `1 ..< blockSize` (`tokenizer.ggml.mask_token_id`).
    public let maskTokenID: Int?
    /// Whether block-internal attention uses a causal mask (`false` for bidirectional DFlash/DFlash2).
    public let isCausal: Bool
    /// When true, applies final logit softcap after the selector bilinear correction.
    public let softcapAfterCorrection: Bool

    public init(
        blockSize: Int,
        convKernelSize: Int = 0,
        convGroupSize: Int = 0,
        selectorRank: Int = 0,
        selectorTopK: Int = 0,
        targetLayers: [Int],
        maskTokenID: Int? = nil,
        isCausal: Bool = false,
        softcapAfterCorrection: Bool = false
    ) {
        self.blockSize = blockSize
        self.convKernelSize = convKernelSize
        self.convGroupSize = convGroupSize
        self.selectorRank = selectorRank
        self.selectorTopK = selectorTopK
        self.targetLayers = targetLayers
        self.maskTokenID = maskTokenID
        self.isCausal = isCausal
        self.softcapAfterCorrection = softcapAfterCorrection
    }

    /// `true` when this checkpoint carries DFlash2's low-rank path selector.
    public var isDFlash2: Bool { selectorRank > 0 && selectorTopK > 0 }
}
