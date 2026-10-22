// swift-tools-version: 6.4

import PackageDescription

/// A local inference engine built as a *plugin host*: the core owns nothing but
/// protocols, a capability model, and a dispatcher, and every compute backend
/// and every model format arrives from outside it.
///
/// The shape is a direct consequence of measurement rather than taste. On this
/// machine the fastest way to do a prefill GEMM and the fastest way to do a
/// decode GEMV are *different pieces of silicon*, and the spread across public
/// APIs for the same fp16 GEMM is 20x (259 GFLOP/s for register-tiled Metal up
/// to 5189 for MPSGraph's fp16 default path). A design that hardcodes one
/// backend throws away most of the machine. So the core asks each backend what
/// it can do and how fast it measured, and picks per operation and per shape.
///
/// Deliberately absent from this package: any private API. The AMX inline asm,
/// the MPSGraph ANE routing, and the `_ANEClient` path all sit behind
/// ``ComputeBackend`` and arrive later without the core changing.
let package = Package(
    name: "Basalt",
    platforms: [.macOS(.v27)],
    products: [
        .library(name: "BasaltCore", targets: ["BasaltCore"]),
        .library(name: "BasaltFormats", targets: ["BasaltFormats"]),
        // Separate from ``BasaltCore`` because it is the only library here with
        // a third-party dependency. A caller that only loads weights and runs a
        // forward pass never links a vocabulary, a Jinja engine, or a JSON
        // parser, and the core stays buildable with nothing checked out.
        .library(name: "BasaltText", targets: ["BasaltText"]),
        .library(name: "BasaltBackends", targets: ["BasaltBackends"]),
        // Kept a separate product from ``BasaltBackends`` so that depending on
        // the engine does not drag in private API. Everything that reaches for
        // `AppleNeuralEngine.framework` is behind this one name, and a client
        // that must stay clean simply does not link it.
        .library(name: "BasaltANE", targets: ["BasaltANE"]),
        // Separate again, and for a different reason from ``BasaltANE``: this
        // one names no private API, but it carries a compiled `default.metallib`
        // as a resource and so forces every client that links it to carry a
        // resource bundle. A caller that only wants the loaders should not.
        .library(name: "BasaltMetal", targets: ["BasaltMetal"]),
        // The CPU matrix coprocessor. Its own product because it carries a C
        // target full of reserved-encoding assembly that exists on no Apple part
        // after the M3, and a client targeting only M4-and-later should be able
        // to leave the whole thing out of its binary rather than link a
        // coprocessor that was removed from the silicon.
        .library(name: "BasaltAMX", targets: ["BasaltAMX"]),
        // BNNS. Public API throughout, no resources, no private symbols — the
        // one accelerator backend with nothing to isolate. It is a separate
        // product only so that a client can pick precisely which frameworks it
        // links, which is the same reason every other backend is one.
        .library(name: "BasaltAccelerate", targets: ["BasaltAccelerate"]),
        // `MPSMatrixMultiplication`. Public API, but it pulls in
        // MetalPerformanceShaders, which a caller that only wants the hand-written
        // kernels in ``BasaltMetal`` has no reason to load.
        .library(name: "BasaltMPS", targets: ["BasaltMPS"]),
        // MPSGraph, kept apart from ``BasaltMPS`` for the reason ``BasaltANE`` is
        // kept apart from everything: it is the only target here that reaches a
        // private key. Forcing a graph onto the GPU needs
        // `MPSGraphCompilationDescriptor.allowedComputeDevices`, which is
        // declared in no SDK header and is set by key-value coding. A client that
        // must name no private API links ``BasaltMPS`` and not this.
        .library(name: "BasaltMPSGraph", targets: ["BasaltMPSGraph"]),
    ],
    dependencies: [
        // The standard's benchmark requirement, and the only way to produce the
        // calibration data the dispatcher consumes without hand-rolling a
        // harness. Considered and rejected: XCTest's `measure`, which reports a
        // mean and a standard deviation rather than the percentiles a hitch
        // shows up in and cannot emit machine-readable output; and a bespoke
        // timing loop, which is what `/tmp/mlceiling` already is and which would
        // have to re-solve warm-up, outlier rejection and allocation counting.
        .package(url: "https://github.com/ordo-one/benchmark", from: "1.29.0"),
        // The vocabulary layer, for ``BasaltText`` only. Considered and
        // rejected: hand-rolling byte-level BPE and SentencePiece, which is a
        // week of work whose failure mode is *silent* — a merge table applied
        // in the wrong order still produces ids, still decodes to something,
        // and only shows up as a model that answers slightly wrong forever. The
        // reference behaviour lives in `huggingface/tokenizers`, this is the
        // port of it that the same organisation maintains, and it carries
        // `swift-jinja` for the chat templates that GGUF and Hugging Face both
        // ship as Jinja source. Apache-2.0, so no licence friction.
        //
        // The cost is real and bounded: five transitive packages, none of which
        // ``BasaltCore`` links.
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.3"),
        // Already in the graph beneath swift-transformers; named here because
        // ``ChatTemplate`` renders to a `String` and the tokenizer's own
        // template call renders straight to ids. The string is the useful
        // artefact — it is what gets logged, diffed against `transformers`, and
        // encoded with special tokens *off* — so the engine drives the template
        // itself rather than through a wrapper that hides it.
        .package(url: "https://github.com/huggingface/swift-jinja", from: "2.4.2"),
        // Reading `tokenizer.json`. Adopted for correctness first and speed
        // second, though the speed is why it was looked at.
        //
        // Correctness: `Config` is decoded through `JSONDecoder`, whose keyed
        // container hands key names out as Swift `String`s — and Swift compares
        // strings by *canonical equivalence*. TinyLlama's vocabulary contains
        // six pairs of distinct code points that are canonically equivalent
        // (Greek tonos against Greek oxia, U+03AF against U+1F77 and five
        // more). Each pair collapsed to one entry, so six token ids decoded to
        // nothing and Greek text came back with characters missing, with no
        // error anywhere. `BinaryDistinctString` exists in that library to
        // prevent exactly this and never got the chance, because the loss
        // happened inside Foundation before the keys reached it. Parsing bytes
        // ourselves is the only way to keep them distinct.
        //
        // Speed, same run, release, on Llama 3.2's 17.2 MB file: `JSONDecoder`
        // into that tree 6.87 s, the tape parse walked into the same tree
        // 0.32 s. A whole tokenizer build went from about fourteen seconds to
        // 1.03 s. The decoder is slow because `Config.init(from:)` tries `Int`,
        // then `Float`, then `Bool` before `String`, so each of ~128k
        // vocabulary strings pays three thrown-and-caught errors.
        //
        // Considered and rejected: `JSONSerialization` into
        // `Config.init([NSString: Any])`, which needs no dependency. It fixes
        // neither problem — it is `String`-keyed too, so it loses the same six
        // entries — and its conversion ends in `fatalError` on an unrecognised
        // type, i.e. a trap on input, in a library.
        //
        // `ADJSONCore` is the engine alone: Foundation-free, no swift-syntax,
        // no macros, and built with `.strictMemorySafety()` as `BasaltCore` is.
        // Pinned to the tag rather than `main`: at `main` it takes `aemi` on a
        // branch, and a branch requirement would propagate into this package's
        // graph, where everything else is pinned by version.
        .package(url: "https://github.com/g-cqd/ADJSON", from: "0.1.1"),
    ],
    targets: [
        .target(name: "BasaltCore", swiftSettings: .strict),
        .target(name: "BasaltFormats", dependencies: ["BasaltCore"], swiftSettings: .strict),
        .target(
            name: "BasaltText",
            dependencies: [
                "BasaltCore",
                .product(name: "Tokenizers", package: "swift-transformers"),
                // `Hub` is named for its `Config` type only. Nothing here
                // reaches the network: every tokenizer is built from a file
                // already on disk or from a header already in memory.
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "ADJSONCore", package: "ADJSON"),
            ],
            swiftSettings: .strict),
        .target(name: "BasaltBackends", dependencies: ["BasaltCore"], swiftSettings: .strict),
        // The only target in this package that names a private framework. It is
        // C because Swift cannot send a message to a class it has no
        // declaration for, and because ARC manages the lifetimes of four
        // objects that hold each other where a malloc'd struct would not.
        .target(
            name: "CBasaltANE",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
                .linkedFramework("IOKit"),
            ]),
        .target(
            name: "BasaltANE", dependencies: ["BasaltCore", "CBasaltANE"],
            swiftSettings: .strict),
        // The GPU. `.process` on the three `.metal` files compiles them into a
        // single `default.metallib` inside the target's resource bundle, which
        // `Bundle.module` finds; the headers are excluded because each is
        // reached by a quoted `#include` from a file beside it rather than by
        // anything SwiftPM needs to know about, and listing one as a resource
        // would copy a header into a shipped bundle.
        .target(
            name: "BasaltMetal",
            dependencies: ["BasaltCore"],
            exclude: [
                "QuantisedDecoders.h", "AttentionParams.h", "TiledStaging.h",
                "TiledEpilogue.h", "Activation.h", "Normalisation.h",
            ],
            resources: [
                .process("Dense.metal"), .process("Quantised.metal"), .process("Fused.metal"),
            ],
            swiftSettings: .strict),
        // The matrix coprocessor's microkernel. C because Swift cannot emit an
        // AMX instruction at all: there is no intrinsic, inline assembly is not
        // a Swift language feature, and the words sit in AArch64 *reserved*
        // encoding space, so they have to be emitted as `.word` from a C or
        // assembly translation unit.
        //
        // Deliberately no `cSettings`. The reference implementation recommended
        // `-O2 -mcpu=apple-m1`, and both turned out to be unnecessary here:
        // SwiftPM already optimises C in release, `_Float16` and the NEON
        // intrinsics in the packer compile at the default `arm64-apple-macosx27`
        // baseline, and the AMX words assemble under any `-mcpu` because they are
        // `.word` literals. Leaving them off matters — `.unsafeFlags` would
        // disqualify this package from ever being a versioned dependency of
        // another, which is a large price for a flag that changes nothing.
        .target(name: "CBasaltAMX"),
        .target(
            name: "BasaltAMX", dependencies: ["BasaltCore", "CBasaltAMX"],
            swiftSettings: .strict),
        // BNNS. `BNNSMatMul` reaches the same coprocessor through public API and
        // is the only fp16 matrix multiply Accelerate offers: there is no
        // `cblas_hgemm` in this build's BLAS at all.
        //
        // C for a reason that has nothing to do with what the API can express
        // and everything to do with this package's build settings: `BNNSMatMul`
        // is deprecated, warnings are errors, and Swift only suppresses a
        // deprecation inside a declaration that is itself deprecated — so the
        // suppression would be viral all the way out to the public method. One
        // translation unit that acknowledges the deprecation where it is true
        // costs less than marking this package's own API deprecated.
        .target(
            name: "CBasaltBNNS",
            linkerSettings: [.linkedFramework("Accelerate")]),
        .target(
            name: "BasaltAccelerate", dependencies: ["BasaltCore", "CBasaltBNNS"],
            swiftSettings: .strict),
        .target(name: "BasaltMPS", dependencies: ["BasaltCore"], swiftSettings: .strict),
        // Depends on ``BasaltMPS`` for the device context and the zero-copy
        // weight wrapper, which are the same VM arithmetic either way. The
        // separation that matters is the other direction: nothing in
        // ``BasaltMPS`` names a private symbol, so a client that must stay clean
        // links that and not this.
        .target(
            name: "BasaltMPSGraph", dependencies: ["BasaltCore", "BasaltMPS"],
            swiftSettings: .strict),
        // Per-block energy and exact DRAM byte counters, from IOReport. C for
        // the same reason as the bridge: the entry points are exported by
        // `libIOReport.dylib` and declared in no SDK header.
        .target(
            name: "CBasaltMeter",
            linkerSettings: [
                .linkedFramework("CoreFoundation"),
                .linkedFramework("IOKit"),
                .linkedLibrary("IOReport"),
            ]),
        .testTarget(
            name: "BasaltANETests",
            // `BasaltBackends` is here and not in the target: the numerical
            // gate checks every compiled region against `ReferenceBackend`, and
            // the oracle belongs in the tests rather than shipped alongside the
            // thing it judges.
            dependencies: ["BasaltANE", "BasaltCore", "BasaltBackends"],
            swiftSettings: .strict),
        .testTarget(
            name: "BasaltCoreTests", dependencies: ["BasaltCore"], swiftSettings: .strict),
        .testTarget(
            name: "BasaltFormatsTests",
            dependencies: ["BasaltFormats", "BasaltCore"],
            swiftSettings: .strict),
        .testTarget(
            name: "BasaltTextTests",
            // `BasaltFormats` is here and not in the target: the round-trip
            // gate loads real checkpoints to get their vocabularies, and the
            // text layer itself needs no loader — it reads a ``ModelWeights``
            // whoever produced it.
            dependencies: ["BasaltText", "BasaltCore", "BasaltFormats"],
            swiftSettings: .strict),
        .testTarget(
            name: "BasaltBackendsTests",
            dependencies: ["BasaltBackends", "BasaltCore", "BasaltFormats"],
            swiftSettings: .strict),
        // Every new backend's tests depend on ``BasaltBackends`` and not the
        // target, for the reason ``BasaltANETests`` and ``BasaltMetalTests``
        // already do: ``ReferenceBackend`` is the acceptance gate, and an oracle
        // shipped alongside the thing it judges stops being independent evidence.
        .testTarget(
            name: "BasaltAMXTests",
            // `CBasaltAMX` is named directly, unlike every other test target
            // here, because the 42 self-checks being ported were written against
            // the C entry points and check things the Swift surface deliberately
            // hides — the untransposed orientation, the packer on its own.
            dependencies: ["BasaltAMX", "CBasaltAMX", "BasaltCore", "BasaltBackends"],
            swiftSettings: .strict),
        .testTarget(
            name: "BasaltAccelerateTests",
            // `CBasaltBNNS` is named directly so the availability probe can be
            // checked on its own, separately from the backend that wraps it.
            dependencies: ["BasaltAccelerate", "CBasaltBNNS", "BasaltCore", "BasaltBackends"],
            swiftSettings: .strict),
        // One suite for both Metal Performance Shaders backends. They are
        // separate *targets* so a client can decline the private key, but they
        // are judged against the same oracle at the same tolerances and share
        // their fixtures.
        .testTarget(
            name: "BasaltMPSTests",
            dependencies: ["BasaltMPS", "BasaltMPSGraph", "BasaltCore", "BasaltBackends"],
            swiftSettings: .strict),
        .testTarget(
            name: "BasaltMetalTests",
            // `BasaltBackends` is here and not in the target, for the same
            // reason ``BasaltANETests`` depends on it: every kernel is judged
            // against ``ReferenceBackend``, and the oracle belongs with the
            // tests rather than shipped alongside the thing it judges.
            // `BasaltFormats` is here for one suite only — the prefill
            // attribution, which prices a region against the checkpoints
            // `bench.py` actually runs rather than against a fixture, because
            // what a projection costs relative to a normalisation is decided by
            // the packing its weights are in.
            // `CBasaltMeter` is here for one suite as well — the traffic
            // census, which asks how many *bytes* a region moves rather than how
            // many seconds it takes. The counter and the dispatch-removal probe
            // answer that question only together: the meter alone is whole-SoC
            // over a window, and removing a category alone is seconds.
            dependencies: [
                "BasaltMetal", "BasaltCore", "BasaltBackends", "BasaltFormats", "CBasaltMeter",
            ],
            swiftSettings: .strict),
        .executableTarget(
            name: "BasaltBenchmarks",
            dependencies: [
                "BasaltBackends", "BasaltCore", "BasaltFormats", "BasaltANE", "BasaltMetal",
                "CBasaltMeter",
                .product(name: "Benchmark", package: "benchmark"),
            ],
            path: "Benchmarks/BasaltBenchmarks",
            swiftSettings: .strictBorrowingThirdParty,
            plugins: [.plugin(name: "BenchmarkPlugin", package: "benchmark")]),
        // The engine under test in the head-to-head comparison against
        // llama.cpp. An executable rather than a test, because the thing being
        // measured includes process start, model load and shader compilation —
        // charging the comparison for what a reader actually waits for.
        .executableTarget(
            name: "BasaltRun",
            dependencies: [
                "BasaltBackends", "BasaltCore", "BasaltFormats", "BasaltMetal", "BasaltText",
                "CBasaltMeter",
            ],
            path: "Benchmarks/Comparison/BasaltRun",
            swiftSettings: .strictBorrowingThirdParty),
        // What the memory system will actually give a decode step, measured
        // rather than assumed. Depends on nothing in this package on purpose: it
        // reads `BasaltMetal`'s `.metal` sources off disk and compiles them at
        // run time, so a kernel can be perturbed — a load widened, a decoder
        // emptied — without rebuilding the engine that ships it.
        .executableTarget(
            name: "GPURoof",
            path: "Benchmarks/GPURoof",
            swiftSettings: .strictBorrowingThirdParty),
    ]
)

extension [SwiftSetting] {
    /// Warnings as errors plus complete concurrency checking, so a data race or
    /// an unhandled case fails the build rather than a review.
    ///
    /// `strictMemorySafety` matters more here than in a pure-domain package:
    /// tensor data is mapped memory read through raw pointers, and the setting
    /// forces every such access to be spelled `unsafe` at the call site so the
    /// small set of places that need auditing stays visible.
    static var strict: Self {
        [
            .swiftLanguageMode(.v6),
            .strictMemorySafety(),
            .enableUpcomingFeature("ExistentialAny"),
            .enableUpcomingFeature("InferIsolatedConformances"),
            .enableUpcomingFeature("InternalImportsByDefault"),
            .enableUpcomingFeature("MemberImportVisibility"),
            .treatAllWarnings(as: .error),
        ]
    }

    /// ``strict`` without strict memory safety, for the one target that calls
    /// into a dependency not written under that rule.
    ///
    /// The benchmark harness exposes a mutable global and unsafe-typed
    /// primitives, so adopting the setting here would mean scattering `unsafe`
    /// over someone else's API rather than over anything this package can
    /// audit. Everything shipped as a library keeps the full setting; nothing
    /// in this target is linked into one.
    static var strictBorrowingThirdParty: Self {
        [
            .swiftLanguageMode(.v6),
            .enableUpcomingFeature("ExistentialAny"),
            .enableUpcomingFeature("InferIsolatedConformances"),
            .enableUpcomingFeature("InternalImportsByDefault"),
            .enableUpcomingFeature("MemberImportVisibility"),
            .treatAllWarnings(as: .error),
        ]
    }
}
