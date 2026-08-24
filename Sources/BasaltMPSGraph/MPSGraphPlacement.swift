import Foundation
import MetalPerformanceShadersGraph
import ObjectiveC

/// Which silicon an MPSGraph executable is allowed to run on.
///
/// **Why this exists at all.** MPSGraph does not tell you where it put your
/// work, and for an fp16 matrix multiply it does not put it on the GPU. That was
/// established with hardware counters rather than with Apple's own debug output:
/// while an fp16 `matrixMultiplication` ran, IOReport's per-block energy showed
/// the GPU drawing idle power and the neural engine drawing **15.6 W**, and the
/// `H11ANEIn` power-state duty cycle moved. The graph is silently on the
/// accelerator.
///
/// That is often *what you want* — it measured 2.2x the same graph forced onto
/// the GPU — but it is never something to be surprised by, because two things
/// follow from it. The first is that the placement decides which calibration
/// entry describes the run, so a backend that lets MPSGraph choose is a backend
/// whose measured numbers are about different hardware from one call to the next.
/// The second is the timing hazard below.
///
/// **The timing hazard, recorded here because this is the type that causes it.**
/// On an accelerator-placed graph, `MTLCommandBuffer.GPUStartTime` and
/// `GPUEndTime` time an *empty command buffer*: they report a rate about
/// **74,000x too fast**. Nothing in the API says so. Wall clock around verified
/// output is the only honest timing on these paths, which is why nothing in this
/// target exposes a GPU-timer duration and why no benchmark should ask one of it.
///
/// **The private part, and how small it is.** The bitmask lives on
/// `MPSGraphCompilationDescriptor.allowedComputeDevices`, a property declared in
/// no SDK header. It is reached by key-value coding — one string — and this file
/// is the only place in the package that names it. The bit values were determined
/// by sweeping: GPU = 1, ANE = 2, CPU = 4.
///
/// **Why an enum and not an `OptionSet`.** The GPU bit is mandatory: a mask of 2
/// alone makes MPSGraph assert, which takes the process down rather than
/// returning an error. An option set would make that combination spellable and
/// leave "do not forget the GPU bit" as a comment somebody has to read. These are
/// the combinations that work, and there is no way to write the one that does
/// not.
public enum MPSGraphPlacement: Sendable, Hashable, CaseIterable {
    /// No mask at all: MPSGraph decides, and for fp16 matrix multiplication it
    /// decides the neural engine. The fastest option on this machine, and the
    /// one whose calibration entry is `ane.mpsgraph` rather than `gpu.mpsgraph`.
    case automatic

    /// GPU only. Deterministic placement, which is what a dispatcher pricing on
    /// measured numbers needs.
    case gpu

    /// GPU or the neural engine, stated rather than inferred.
    case gpuOrNeuralEngine

    /// GPU or the CPU.
    case gpuOrCPU

    /// Anything the framework likes, with every bit set explicitly.
    case any

    /// The bitmask, or `nil` for ``automatic``, which sets no key.
    var mask: UInt64? {
        switch self {
        case .automatic: nil
        case .gpu: 1
        case .gpuOrNeuralEngine: 3
        case .gpuOrCPU: 5
        case .any: 7
        }
    }

    /// The key this is written to. Named once.
    static let key = "allowedComputeDevices"

    /// Whether this build of MPSGraph still has the private property.
    ///
    /// Checked with the Objective-C runtime rather than by writing the key and
    /// hoping: `setValue(_:forKey:)` against a key that does not exist raises
    /// `NSUnknownKeyException`, which Swift cannot catch, so an absent property
    /// would be a crash instead of a fallback. This is the whole reason the
    /// private surface is one *read* as well as one write.
    ///
    /// - Complexity: O(1).
    public static var isSupported: Bool {
        unsafe class_getProperty(MPSGraphCompilationDescriptor.self, key) != nil
    }

    /// A compilation descriptor carrying this placement.
    ///
    /// - Returns: `nil` when a mask is wanted and the property is absent, so a
    ///   caller that asked for GPU-only placement is told it cannot be had rather
    ///   than being given the default routing under its name.
    /// - Complexity: O(1).
    func descriptor() -> MPSGraphCompilationDescriptor? {
        let descriptor = MPSGraphCompilationDescriptor()
        guard let mask else { return descriptor }
        guard Self.isSupported else { return nil }
        descriptor.setValue(NSNumber(value: mask), forKey: Self.key)
        return descriptor
    }

    /// Which calibration entry describes a run at this placement.
    ///
    /// Not cosmetic. ``automatic`` measured 5115 GFLOP/s in fp16 on the neural
    /// engine against 2287 for the same graph pinned to the GPU, so filing both
    /// under one name would give the dispatcher a number that is wrong by 2.2x in
    /// whichever direction it guessed.
    var calibrationIdentifier: String {
        self == .automatic ? "ane.mpsgraph" : "gpu.mpsgraph"
    }
}
