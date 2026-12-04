// swift-tools-version: 6.4
import PackageDescription

// Basalt's measurement executables, in a package of their own so that a client of the engine never resolves
// the benchmark framework. It depends on Basalt by path, so it measures the working tree: the before and after
// of the change being made.
//
//   BasaltBenchmarks   ordo-one package-benchmark suites       cd Benchmarks && swift package benchmark
//   BasaltRun          the engine under the llama.cpp comparison   Comparison/build.sh, then Comparison/bench.py
//   GPURoof            what the memory system gives a decode step  swift run -c release GPURoof
//
// Build output lands in Benchmarks/.build, which is where the comparison scripts look for BasaltRun.
let strictSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility"),
    .treatAllWarnings(as: .error)
]

let package = Package(
    name: "basalt-benchmarks",
    platforms: [.macOS(.v27)],
    dependencies: [
        .package(path: ".."),
        // Exact, like every other benchmark pin in the ecosystem: a harness that moves under the numbers changes
        // the numbers. 1.36.2 is the version the suites were measured with.
        .package(url: "https://github.com/ordo-one/benchmark", exact: "1.36.2")
    ],
    targets: [
        // No strict memory safety here, unlike the engine: the benchmark harness exposes a mutable global and
        // unsafe-typed primitives, and adopting the setting would mean scattering `unsafe` over someone else's
        // API rather than over anything this package can audit.
        .executableTarget(
            name: "BasaltBenchmarks",
            dependencies: [
                .product(name: "BasaltBackends", package: "Basalt"),
                .product(name: "BasaltCore", package: "Basalt"),
                .product(name: "BasaltFormats", package: "Basalt"),
                .product(name: "BasaltANE", package: "Basalt"),
                .product(name: "BasaltMetal", package: "Basalt"),
                .product(name: "CBasaltMeter", package: "Basalt"),
                .product(name: "Benchmark", package: "benchmark")
            ],
            path: "BasaltBenchmarks",
            swiftSettings: strictSettings,
            plugins: [.plugin(name: "BenchmarkPlugin", package: "benchmark")]),
        // The engine under test in the head-to-head comparison against llama.cpp. An executable rather than a
        // test, because the thing being measured includes process start, model load and shader compilation —
        // charging the comparison for what a reader actually waits for.
        .executableTarget(
            name: "BasaltRun",
            dependencies: [
                .product(name: "BasaltAccelerate", package: "Basalt"),
                .product(name: "BasaltAMX", package: "Basalt"),
                .product(name: "BasaltANE", package: "Basalt"),
                .product(name: "BasaltBackends", package: "Basalt"),
                .product(name: "BasaltCore", package: "Basalt"),
                .product(name: "BasaltFormats", package: "Basalt"),
                .product(name: "BasaltMetal", package: "Basalt"),
                .product(name: "BasaltText", package: "Basalt"),
                .product(name: "CBasaltMeter", package: "Basalt")
            ],
            path: "Comparison/BasaltRun",
            swiftSettings: strictSettings),
        // Depends on nothing in Basalt on purpose: it reads BasaltMetal's `.metal` sources off disk and compiles
        // them at run time, so a kernel can be perturbed — a load widened, a decoder emptied — without
        // rebuilding the engine that ships it.
        .executableTarget(
            name: "GPURoof",
            path: "GPURoof",
            swiftSettings: strictSettings)
    ]
)
