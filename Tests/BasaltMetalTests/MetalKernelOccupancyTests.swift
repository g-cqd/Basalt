import Metal
import Testing

@testable import BasaltMetal

/// What the register allocator did to each GEMV, pinned.
///
/// `maxTotalThreadsPerThreadgroup` is the driver's statement of how many
/// threads of a pipeline one core can hold resident — 1024 when registers are
/// comfortable, less when they are not. It is a **signal, not a verdict**: the
/// fastest `q4_K` kernel this project has measured sits at 640, beating a
/// redesign that restored 1024 at every shape, because two independent row
/// streams hide more latency than the residency they cost. So this suite does
/// not demand 1024; it demands that the set of kernels below 1024 is the set
/// someone *measured and chose*, so that a register spill introduced by an
/// innocent-looking edit is a test failure rather than a silent 20% nobody
/// attributes for a week.
@Suite("GEMV occupancy, pinned")
struct MetalKernelOccupancyTests {
    @Test("every kernel below full occupancy is there on purpose")
    func pinnedBelowFull() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        // Measured on this machine's compiler; a macOS update that moves them
        // is worth knowing about too, which is what the equality buys.
        let chosen: [MetalKernel: Int] = [
            .gemvMLX4Normalising: 832,
            .gemvQ4_KBlock: 640,
            // The `q5_K` super-block form is the `q4_K` one with a fifth-bit plane read beside the nibbles, and sits
            // where it does: two row streams a lane, 640 threads resident.
            .gemvQ5_KBlock: 640,
            .gemvQ4_KBlockNormalising: 512,
            .gemvQ5_KBlockNormalising: 576,
            .gemvQ6_KBlockNormalising: 832,
            // The `q4_0` twin carries the rms reduction's registers beside the block body's two activation arrays. It is never
            // dispatched (`normalisingFoldPays` is false for `q4_0`); the plain kernel it pairs with holds 1024.
            .gemvQ4_0BlockNormalising: 832
        ]
        var below: [MetalKernel: Int] = [:]
        for kernel in MetalKernel.allCases where kernel.rawValue.hasPrefix("gemv_") {
            let limit = context.pipeline(kernel).maxTotalThreadsPerThreadgroup
            // 256 threads is the dispatch width; 512 is the lowest any chosen
            // kernel reaches. Below that is a spill nothing has priced.
            #expect(
                limit >= 512,
                "\(kernel.rawValue) holds \(limit) threads; nothing this crowded was chosen")
            if limit < 1024 { below[kernel] = limit }
        }
        #expect(
            below == chosen,
            "the kernels below full occupancy are \(below), not the chosen \(chosen) — either a register spill crept in, or a measured choice needs recording here"
        )
    }
}
