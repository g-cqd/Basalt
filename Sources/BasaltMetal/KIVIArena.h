#pragma once
#include <metal_stdlib>
using namespace metal;

#define KIVI_GROUP 32u

inline ulong kivi_align16(ulong n) { return (n + 15ul) & ~15ul; }

struct KIVIKeyArena {
    device uchar *packed;
    device half2 *params;
    device half *residual;
    device int *owners;

    static inline KIVIKeyArena resolve(
        device uchar *arena, uint totalPlanes, uint slotBlocks, uint dim, uint bytesPerChan
    ) {
        const ulong pOff = kivi_align16((ulong)totalPlanes * slotBlocks * dim * bytesPerChan);
        const ulong rOff = kivi_align16(pOff + (ulong)totalPlanes * slotBlocks * dim * 4ul);
        const ulong oOff = kivi_align16(rOff + (ulong)totalPlanes * KIVI_GROUP * dim * 2ul);
        return {
            arena,
            (device half2 *)(arena + pOff),
            (device half *)(arena + rOff),
            (device int *)(arena + oOff)
        };
    }
};

struct KIVIKeyPlaneConst {
    device const uchar *packed;
    device const half2 *params;
    device const half2 *res2;
    device const int *owners;

    static inline KIVIKeyPlaneConst resolve(
        device const uchar *arena, uint totalPlanes, uint slotBlocks, uint dim, uint bytesPerChan,
        uint plane
    ) {
        const ulong pOff = kivi_align16((ulong)totalPlanes * slotBlocks * dim * bytesPerChan);
        const ulong rOff = kivi_align16(pOff + (ulong)totalPlanes * slotBlocks * dim * 4ul);
        const ulong oOff = kivi_align16(rOff + (ulong)totalPlanes * KIVI_GROUP * dim * 2ul);
        return {
            arena + (ulong)plane * slotBlocks * dim * bytesPerChan,
            (device const half2 *)(arena + pOff) + (ulong)plane * slotBlocks * dim,
            (device const half2 *)(arena + rOff) + (ulong)plane * KIVI_GROUP * (dim / 2u),
            (device const int *)(arena + oOff) + (ulong)plane * KIVI_GROUP
        };
    }
};

struct KIVIValArena {
    device uchar *packed;
    device half2 *params;

    static inline KIVIValArena resolve(device uchar *arena, uint totalPlanes, uint cap, uint bytesPerHead) {
        const ulong pOff = kivi_align16((ulong)totalPlanes * cap * bytesPerHead);
        return { arena, (device half2 *)(arena + pOff) };
    }
};

struct KIVIValPlaneConst {
    device const uchar *packed;
    device const half2 *params;

    static inline KIVIValPlaneConst resolve(
        device const uchar *arena, uint totalPlanes, uint cap, uint bytesPerHead, uint headGroups,
        uint plane
    ) {
        const ulong pOff = kivi_align16((ulong)totalPlanes * cap * bytesPerHead);
        return {
            arena + (ulong)plane * cap * bytesPerHead,
            (device const half2 *)(arena + pOff) + (ulong)plane * cap * headGroups
        };
    }
};
