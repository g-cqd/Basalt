// swift-tools-version: 6.4

import PackageDescription

/// A local inference engine built as a *plugin host*: the core owns nothing but
/// protocols, a capability model, and a dispatcher, and every compute backend
/// and every model format arrives from outside it.
///
/// Different workloads can favour different providers. Capability and precision
/// checks come before cost estimates; historical kernel rates from another
/// machine, OS build or placement mode are not a universal backend ranking.
/// Compiled Metal is the current inference baseline, with other providers
/// explicitly selectable for the operations and precision they implement.
///
/// Private API is confined, not absent: the neural engine bridge, the AMX
/// microkernel, the IOReport meter and MPSGraph's device key each live in a
/// target of their own behind ``ComputeBackend``, so a client that must stay
/// clean links products that name none of them, and the core never does.
///
/// Measurement executables live in `Benchmarks/Package.swift`, so a client of
/// the engine never resolves the benchmark framework.
let package = Package(
    name: "Basalt",
    platforms: [.macOS(.v15), .iOS(.v18), .tvOS(.v18), .visionOS(.v2)],
    products: [
        .library(name: "BasaltCore", targets: ["BasaltCore"]),
        .library(name: "BasaltFormats", targets: ["BasaltFormats"]),
        // Separate from ``BasaltCore`` because it is the only library here with
        // a third-party dependency. A caller that only loads weights and runs a
        // forward pass never links a vocabulary, a Jinja engine, or a JSON
        // parser, and the core stays buildable with nothing checked out.
        .library(name: "BasaltText", targets: ["BasaltText"]),
        // Constrained decoding to a JSON Schema: a byte automaton over a schema document, read and judged by
        // AemiJSON. Separate from `BasaltCore` so the core links no JSON engine.
        .library(name: "BasaltStructured", targets: ["BasaltStructured"]),
        .library(name: "BasaltBackends", targets: ["BasaltBackends"]),
        // Kept a separate product from ``BasaltBackends`` so that depending on
        // the engine does not drag in private API. Everything that reaches for
        // `AppleNeuralEngine.framework` is behind this one name, and a client
        // that must stay clean simply does not link it.
        .library(name: "BasaltANE", targets: ["BasaltANE"]),
        // 100% public SIP-safe CoreML ANE surface (`CVPixelBuffer` zero-copy, `MLComputePlan` gate,
        // 1-token numerical canary, persistent `.mlmodelc` cache) available even with `traits: []`.
        .library(name: "BasaltCoreML", targets: ["BasaltCoreML"]),
        // Separate again, and for a different reason from ``BasaltANE``: this
        // one names no private API, but it carries a compiled `default.metallib`
        // as a resource and so forces every client that links it to carry a
        // resource bundle. A caller that only wants the loaders should not.
        .library(name: "BasaltMetal", targets: ["BasaltMetal"]),
        // The CPU matrix coprocessor. Its own product because it carries a C
        // target full of reserved-encoding assembly with no SDK availability
        // promise. The runtime instruction probe, not a chip-generation label,
        // decides availability; clients can leave this product out entirely.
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
        // High-level, HTTP-free in-process inference session (`BasaltEngineSession`), header-only
        // checkpoint inspection (`ModelInfo`), multi-model LRU registry (`BasaltModelRegistry`),
        // sampling defaults, multimodal image loader, and sandbox-safe Hugging Face GGUF puller
        // (`HuggingFaceModelPuller`) — consumable directly by macOS apps depending on `g-cqd/Basalt`.
        .library(name: "BasaltEngine", targets: ["BasaltEngine"]),
        // First-class Apple `FoundationModels.LanguageModel` + `LanguageModelExecutor` provider
        // so any GGUF checkpoint runs natively inside `FoundationModels.LanguageModelSession`
        // with `@Generable` guided generation (via Basalt's `JSONGrammar`), `Tool` calling,
        // `Transcript` streaming, reasoning tags, and KV-cache prefix reuse.
        .library(name: "BasaltFoundationModels", targets: ["BasaltFoundationModels"]),
        // Standalone Apple Silicon hardware-acceleration SDK (zero LLM / tokenizer dependencies):
        // exposes runtime capability probing (`SiliconCapabilities`), native NEON ANE shader
        // compilation & zero-copy Metal↔ANE `IOSurface` + `MTLSharedEvent` pipelining (`ANEShader`,
        // `MetalANEEventBridge`), AGX binary-archive auditing (`AGXBinaryArchive`), and AMX
        // FP16/BF16/GENLUT Q4 matrix kernels (`AMXCompute`) for game engines and custom shaders.
        .library(name: "BasaltSilicon", targets: ["BasaltSilicon"]),
        // Per-block energy and exact DRAM byte counters. A product only so the
        // benchmarks package can link it; it names IOReport, a private library,
        // and is for measurement, never for a shipped client.
        .library(name: "CBasaltMeter", targets: ["CBasaltMeter"])
    ],
    // `HuggingFaceTokenizers`: opt-in trait (disabled by default) because `huggingface/swift-transformers`
    // currently caps `swift-crypto` at `< 5.0.0`, while `Aemi` requires `swift-crypto >= 5.2.0` (the first
    // version past its published advisories). With the trait off, Basalt resolves cleanly against the family
    // on `swift-crypto` 5.x and uses its native `BasaltCore.GGUFTokenizer` + `BasaltText` (`ChatTemplate`,
    // `GGUFVocabulary`, `TokenPieces`, `TokenStreamDecoder`, `PieceEncoding`, `SentencePieceMerges`).
    // Re-enable as a default trait once `huggingface/swift-transformers` and `swift-huggingface` accept
    // `swift-crypto` 5.x.
    traits: [
        .default(enabledTraits: ["ANE", "AMX"]),
        .trait(
            name: "ANE",
            description:
                "Enable Apple Neural Engine (`BasaltANE`) and `BasaltSilicon` / direct-AIR acceleration inside `BasaltEngine` and `BasaltMetal`. Disable (`traits: []`) for 100% public Apple APIs."
        ),
        .trait(
            name: "AMX",
            description:
                "Enable CPU AMX coprocessor kernels (`BasaltAMX`) inside `BasaltEngine`. Disable (`traits: []`) for 100% public Apple APIs."
        ),
        .trait(
            name: "HuggingFaceTokenizers",
            description:
                "Build BasaltText's ModelTokenizer with huggingface/swift-transformers (requires swift-crypto < 5 until upstream bumps)."
        )
    ],
    dependencies: [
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
        // `AemiJSONCore` is the engine alone: Foundation-free, no swift-syntax,
        // no macros, and built with `.strictMemorySafety()` as `BasaltCore` is.
        //
        // AemiJSON is also what constrained decoding is judged against and
        // reads its schemas with: its strict RFC 8259 parser and its JSON Schema
        // validator are the oracle for the byte automaton in `BasaltStructured`,
        // so the engine owns no second opinion about what valid JSON is.
        //
        // Pinned by revision, the ecosystem's mechanism: AemiJSON itself pins
        // `aemi` by revision, which a version requirement cannot resolve, and the
        // two revisions below are the ones AemiJSON's `main` names together.
        .package(
            url: "https://github.com/g-cqd/AemiJSON.git",
            from: "0.2.13"),
        // Shared low-level primitives (`AemiKernel`'s UTF-8 validation, which
        // defines what a well-formed string is), and the `lint` and `format`
        // command plugins `Scripts/quality.sh` and the reusable workflow run.
        .package(
            url: "https://github.com/g-cqd/Aemi.git",
            from: "0.1.15"),
        // Vector quantization foundation (`BetaLloydMaxCodebook`, `BlockHadamardRotation`) shared with `AemiSearch`.
        .package(
            url: "https://github.com/g-cqd/AemiSearch.git",
            from: "0.2.9"),
        // Formal `@Spec` / `@Proof` annotations verified by `fcheck verify` (Z3 SMT2 + Lean 4) & `fcheck proofs`.
        .package(
            url: "https://github.com/g-cqd/Contracts.git",
            from: "0.2.9"),
        // Linear-time RE# symbolic derivative DFA engine (Varatalu, Veanes & Ernits, POPL 2025)
        // for regex-constrained decoding and JSON Schema `pattern` enforcement in `BasaltStructured`.
        // Already in the resolved graph beneath `AemiJSON`; pinned to the exact same revision.
        .package(
            url: "https://github.com/g-cqd/AemiRegex.git",
            from: "0.1.4"),
        // Runtime-verified Objective-C interop for the isolated private-API targets (`BasaltMPSGraph`,
        // `BasaltANE`): checks selector existence and type encodings once against the live ObjC runtime,
        // records every resolution for ADR-0002 drift canaries, and uses direct IMP fast paths with
        // `@try/@catch` containment so missing or renamed selectors fail cleanly instead of crashing.
        .package(
            url: "https://github.com/g-cqd/Abysm.git",
            from: "0.1.4")
    ],
    targets: [
        // Formally verified zero-copy C11 static XCFramework built from `AlSources/basalt_bridge.al`
        // (`proven mod basalt.al_bridge`, `al verify --auto`, `al bundle --xcframework`).
        .binaryTarget(
            name: "CAlBasalt",
            path: "Artifacts/CAlBasalt.xcframework"
        ),
        .target(
            name: "BasaltCore",
            dependencies: [
                .target(name: "CAlBasalt", condition: .when(platforms: [.macOS, .iOS])),
                .product(name: "AemiJSON", package: "AemiJSON"),
                .product(name: "AemiKernels", package: "Aemi"),
                .product(name: "AemiIO", package: "Aemi"),
                .product(name: "AemiVector", package: "AemiSearch"),
                .product(name: "Contracts", package: "Contracts")
            ],
            swiftSettings: .strict),
        .target(
            name: "BasaltCoreML",
            dependencies: [],
            swiftSettings: .strict),
        .target(
            name: "BasaltFormats",
            dependencies: ["BasaltCore", .product(name: "AemiJSON", package: "AemiJSON")],
            swiftSettings: .strict),
        .target(
            name: "BasaltText",
            dependencies: [
                "BasaltCore",
                .product(
                    name: "Tokenizers", package: "swift-transformers",
                    condition: .when(traits: ["HuggingFaceTokenizers"])),
                // `Hub` is named for its `Config` type only. Nothing here
                // reaches the network: every tokenizer is built from a file
                // already on disk or from a header already in memory.
                .product(
                    name: "Hub", package: "swift-transformers",
                    condition: .when(traits: ["HuggingFaceTokenizers"])),
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "AemiJSON", package: "AemiJSON"),
                .product(name: "AemiJSONCore", package: "AemiJSON")
            ],
            swiftSettings: .strict),
        .target(
            name: "BasaltStructured",
            dependencies: [
                "BasaltCore",
                .product(name: "AemiJSONCore", package: "AemiJSON"),
                .product(name: "AemiKernel", package: "Aemi"),
                .product(name: "AemiRegex", package: "AemiRegex")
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
                .linkedFramework("IOKit")
            ]),
        .target(
            name: "BasaltANE",
            dependencies: [
                "BasaltCore", "BasaltSilicon", "CBasaltANE", .product(name: "Abysm", package: "Abysm")
            ],
            swiftSettings: .strict,
            linkerSettings: [.linkedFramework("Metal")]),
        // The GPU. `.process` on the three `.metal` files compiles them into a
        // single `default.metallib` inside the target's resource bundle, which
        // `Bundle.module` finds; the headers are excluded because each is
        // reached by a quoted `#include` from a file beside it rather than by
        // anything SwiftPM needs to know about, and listing one as a resource
        // would copy a header into a shipped bundle.
        .target(
            name: "BasaltMetal",
            dependencies: [
                "BasaltCore",
                .target(name: "BasaltSilicon", condition: .when(traits: ["ANE"])),
                .product(name: "AemiVector", package: "AemiSearch")
            ],
            exclude: [
                "QuantisedDecoders.h", "AttentionParams.h", "TiledStaging.h",
                "TiledEpilogue.h", "Activation.h", "Normalisation.h",
                "Rotary.h", "HybridChunkedHelpers.h", "KIVIArena.h"
            ],
            resources: [
                .process("Dense.metal"), .process("Quantised.metal"), .process("Fused.metal"),
                .process("Attention.metal"), .process("AttentionKIVI.metal"),
                .process("AttentionTurboQuant.metal"), .process("DFlash2.metal"),
                .process("Flash.metal"), .process("FlashDecode.metal"),
                .process("Hybrid.metal"), .process("HybridChunked.metal"),
                .process("PackedGEMM.metal"), .process("Sampling.metal"), .process("Tiled.metal")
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
            name: "BasaltMPSGraph",
            dependencies: [
                "BasaltCore", "BasaltMPS", .product(name: "Abysm", package: "Abysm")
            ],
            swiftSettings: .strict),
        .target(
            name: "BasaltEngine",
            dependencies: [
                "BasaltCore", "BasaltFormats", "BasaltBackends",
                .target(name: "BasaltMetal", condition: .when(platforms: [.macOS, .iOS, .tvOS, .visionOS])),
                .target(name: "BasaltCoreML", condition: .when(platforms: [.macOS, .iOS, .tvOS, .visionOS])),
                "BasaltStructured",
                .target(name: "BasaltAMX", condition: .when(platforms: [.macOS], traits: ["AMX"])),
                .target(name: "BasaltAccelerate", condition: .when(platforms: [.macOS, .iOS, .tvOS, .visionOS])),
                .target(name: "BasaltANE", condition: .when(platforms: [.macOS], traits: ["ANE"])),
                "BasaltText",
                .product(name: "AemiDigest", package: "Aemi"),
                .product(name: "AemiJSON", package: "AemiJSON")
            ],
            swiftSettings: .strict),
        .testTarget(
            name: "BasaltEngineTests",
            dependencies: ["BasaltEngine", "BasaltCore"],
            swiftSettings: .strict),
        .target(
            name: "BasaltFoundationModels",
            dependencies: ["BasaltEngine", "BasaltCore", "BasaltStructured"],
            swiftSettings: .strict),
        .target(
            name: "BasaltSilicon",
            dependencies: ["CBasaltANE", "CBasaltAMX"],
            swiftSettings: .strict,
            linkerSettings: [.linkedFramework("Metal")]),
        .testTarget(
            name: "BasaltSiliconTests",
            dependencies: ["BasaltSilicon"],
            swiftSettings: .strict),
        // Per-block energy and exact DRAM byte counters, from IOReport. C for
        // the same reason as the bridge: the entry points are exported by
        // `libIOReport.dylib` and declared in no SDK header.
        .target(
            name: "CBasaltMeter",
            linkerSettings: [
                .linkedFramework("CoreFoundation"),
                .linkedFramework("IOKit"),
                .linkedLibrary("IOReport")
            ]),
        .testTarget(
            name: "BasaltANETests",
            // `BasaltBackends` is here and not in the target: the numerical
            // gate checks every compiled region against `ReferenceBackend`, and
            // the oracle belongs in the tests rather than shipped alongside the
            // thing it judges.
            dependencies: [
                "BasaltANE", "BasaltCore", "BasaltCoreML", "BasaltSilicon", "BasaltBackends", "BasaltFormats"
            ],
            swiftSettings: .strict),
        // Reads `docs/` from disk and checks the documentation law's shape. Depends on nothing in the
        // engine on purpose: it must keep passing while the engine does not build.
        .testTarget(name: "BasaltDocumentationTests", swiftSettings: .strict),
        .testTarget(
            name: "BasaltFoundationModelsTests",
            dependencies: ["BasaltFoundationModels", "BasaltCore"],
            swiftSettings: .strict),
        // The grammar is judged by AemiJSON, not by this repository: its strict RFC 8259 parser says what is
        // valid JSON and its JSON Schema validator says what conforms. The umbrella product is test-only, so
        // swift-syntax and the macros never reach a client of the engine.
        .testTarget(
            name: "BasaltStructuredTests",
            dependencies: [
                "BasaltStructured", "BasaltCore", "BasaltFormats", "BasaltBackends",
                .product(name: "AemiJSON", package: "AemiJSON"),
                .product(name: "AemiKernel", package: "Aemi"),
                .product(name: "AemiRegex", package: "AemiRegex")
            ],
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
                "BasaltMetal", "BasaltCore", "BasaltBackends", "BasaltFormats", "CBasaltMeter"
            ],
            swiftSettings: .strict)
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
            .treatAllWarnings(as: .error)
        ]
    }
}

for t in package.targets
where [
    "BasaltAMX", "BasaltANE", "BasaltANETests", "BasaltBackendsTests", "BasaltCore", "BasaltEngine",
    "BasaltEngineTests", "BasaltFoundationModelsTests", "BasaltMPS", "BasaltMPSGraph", "BasaltMetal",
    "BasaltMetalTests", "BasaltSilicon", "BasaltStructured", "BasaltStructuredTests"
]
.contains(t.name) {
    if !t.dependencies.contains(where: {
        if case .productItem(name: "AemiKernel", _, _, _) = $0 { return true }
        if case .productItem(name: "Aemi", _, _, _) = $0 { return true }
        return false
    }) {
        t.dependencies.append(.product(name: "AemiKernel", package: "Aemi"))
    }
}
