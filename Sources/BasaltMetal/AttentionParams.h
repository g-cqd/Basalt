// CacheParams and AttentionParams are raw setBytes payloads read by both Attention.metal and Flash.metal, and by the same two structs in Swift's MetalKernel.swift: a field added in the middle of any one copy reinterprets every field after it and produces fluent output instead of failing to compile.
#ifndef BASALT_ATTENTION_PARAMS_H
#define BASALT_ATTENTION_PARAMS_H

struct CacheParams {
    uint headCount;     // key/value heads
    uint headDimension;
    uint capacity;
    uint slot;          // ring slot this step's first position goes into
    uint layer;
    uint tokenCount;
    // Appended, not inserted (same reason as above): these three matter only when the key rotation was folded into the append.
    uint hasRope;       // whether buffers 5 and 6 are this step's rotation tables
    uint interleaved;   // (i, i+1) rather than (i, i + headDimension/2)
    uint tableOffset;   // element offset at which this step's tables begin
    uint layerCount;    // total cache layers (patched per cache; used by KIVI arena layout)
    uint cacheHeadStride; // stride per cached position in elements (0 == headDimension; > headDimension when cache is padded for mixed-width layers like Gemma 4 256/512)
    uint layerSlotOffset; // cumulative slot offset sum_{j < layer} cap[j] (0 for layer 0 or uniform legacy callers)
};

struct AttentionParams {
    uint headCount;
    uint keyValueHeadCount;
    uint headDimension;
    uint length;     // positions resident after this step's append
    uint tokenCount;
    uint capacity;
    uint start;      // ring slot of the oldest resident position
    uint layer;
    float scale;
    uint layerCount; // total cache layers (patched per cache; used by KIVI arena layout)
    uint splitCount; // Flash-Decoding split-K partition count (1 when unpartitioned)
    uint bidirectional; // 1 when encoder attention sees all `p.length` keys without causal mask
    uint slidingWindow; // > 0 limits each query row to the last `slidingWindow` visible positions
    uint cacheHeadStride; // stride per cached position in elements (0 == headDimension; patched from cache.shape.headDimension)
    uint layerSlotOffset; // cumulative slot offset sum_{j < layer} cap[j] (0 for layer 0 or uniform legacy callers)
};

/// Single-dispatch decode attention fusing Q RoPE + K RoPE + KV cache append + online-softmax split-K
/// reduction + butterfly merge into ONE launch (eliminating the rope_apply + kv_append dispatches and
/// two memory barriers per layer; inspired by AGXForge attn_twin.metal).
struct FusedDecodeAttentionParams {
    uint headCount;
    uint keyValueHeadCount;
    uint headDimension;
    uint length;            // positions resident AFTER this step's append (patched per token)
    uint capacity;          // ring capacity (patched per token)
    uint start;             // ring slot of oldest resident position (patched per token)
    uint appendSlot;        // ring slot where this step's K/V is written (patched per token)
    uint layer;
    float scale;
    uint slidingWindow;     // > 0 limits query to the last slidingWindow resident positions
    uint cacheHeadStride;   // stride per cached position in elements (0 == headDimension; patched)
    uint hasQueryRope;      // 1 if queryCos/querySin rotate queries in-kernel
    uint hasKeyRope;        // 1 if keyCos/keySin rotate keys in-kernel before storing
    uint interleaved;       // 1 for GGUF (i, i+1), 0 for HF/MLX (i, i + headDimension/2)
    uint queryTableOffset;  // chained decode step offset into queryCos/querySin
    uint keyTableOffset;    // chained decode step offset into keyCos/keySin
    uint splitCount;        // > 1 partitions visible KV ring across tg.z splits (fused split-K stage 1)
    uint layerSlotOffset;   // cumulative slot offset sum_{j < layer} cap[j] (0 for layer 0 or uniform legacy callers)
};

#endif
