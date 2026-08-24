// The two constant layouts every kernel that touches the key/value ring reads.
//
// A header rather than a repeated declaration, unlike `FUSED_THREADS`, because
// these are *layouts* and not geometry: `Attention.metal` and `Flash.metal` are
// handed the same `setBytes` payload by the same encoder, so a field added to
// one copy and not the other would not fail to compile — it would reinterpret
// every field after it and produce fluent output. The Swift side declares the
// same two structs in `MetalKernel.swift` and every attention test checks one
// against the other.
#ifndef BASALT_ATTENTION_PARAMS_H
#define BASALT_ATTENTION_PARAMS_H

struct CacheParams {
    uint headCount;     // key/value heads
    uint headDimension;
    uint capacity;
    uint slot;          // ring slot this step's first position goes into
    uint layer;
    uint tokenCount;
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
    uint chunkCount; // threadgroups the cached positions are split across
    float scale;
};

#endif
