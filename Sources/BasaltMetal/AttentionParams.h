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
};

#endif
