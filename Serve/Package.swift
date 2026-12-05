// swift-tools-version: 6.4

import PackageDescription

// Basalt's unified CLI (`basalt`) + OpenAI-compatible HTTP/1.1+2+3/SSE + Model Context Protocol (MCP) server.
//
// Kept in a companion package (mirroring `Benchmarks/Package.swift`) for two reasons:
// 1. Library clients embedding the inference engine or `BasaltFoundationModels` never pull HTTP/TLS/MCP deps.
// 2. Depends on `Basalt` with `traits: []` so `swift-transformers` (currently capped at `swift-crypto < 5`)
//    is omitted while `AemiHTTP` + `AemiMCP` resolve cleanly on `swift-crypto 5.x` alongside `BasaltCore.GGUFTokenizer`.
let strictSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .strictMemorySafety(),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility"),
    .treatAllWarnings(as: .error)
]

let package = Package(
    name: "basalt-cli",
    platforms: [.macOS(.v27)],
    products: [
        .library(name: "BasaltServer", targets: ["BasaltServer"]),
        .executable(name: "basalt", targets: ["BasaltCLI"])
    ],
    dependencies: [
        .package(path: "..", traits: []),
        .package(
            url: "https://github.com/g-cqd/Aemi.git",
            revision: "b86504c0479f3e566490e447febc8d70a621822b"),
        .package(
            url: "https://github.com/g-cqd/AemiJSON.git",
            revision: "c8279962315caa365e273f85da512b64ac046e6b"),
        .package(
            url: "https://github.com/g-cqd/AemiHTTP.git",
            revision: "25309673cd9dfaf09d6e46fcbf0d11c2f07f1cd8"),
        .package(
            url: "https://github.com/g-cqd/AemiMCP.git",
            revision: "ea5198c9320790f463e4b3da18440584c1ce9c9f")
    ],
    targets: [
        .target(
            name: "BasaltServer",
            dependencies: [
                .product(name: "BasaltCore", package: "Basalt"),
                .product(name: "BasaltFormats", package: "Basalt"),
                .product(name: "BasaltBackends", package: "Basalt"),
                .product(name: "BasaltMetal", package: "Basalt"),
                .product(name: "BasaltANE", package: "Basalt"),
                .product(name: "BasaltAMX", package: "Basalt"),
                .product(name: "BasaltAccelerate", package: "Basalt"),
                .product(name: "BasaltStructured", package: "Basalt"),
                .product(name: "AemiJSON", package: "AemiJSON"),
                .product(name: "AemiJSONCore", package: "AemiJSON"),
                .product(name: "AemiHTTP", package: "AemiHTTP"),
                .product(name: "HTTPCore", package: "AemiHTTP"),
                .product(name: "HTTPServer", package: "AemiHTTP"),
                .product(name: "AemiMCP", package: "AemiMCP"),
                .product(name: "AemiMCPHTTP", package: "AemiMCP")
            ],
            swiftSettings: strictSettings),
        .executableTarget(
            name: "BasaltCLI",
            dependencies: [
                "BasaltServer",
                .product(name: "BasaltCore", package: "Basalt"),
                .product(name: "BasaltFoundationModels", package: "Basalt"),
                .product(name: "AemiJSON", package: "AemiJSON"),
                .product(name: "AemiHTTP", package: "AemiHTTP"),
                .product(name: "HTTPServer", package: "AemiHTTP"),
                .product(name: "HTTPTransport", package: "AemiHTTP"),
                .product(name: "AemiMCP", package: "AemiMCP")
            ],
            swiftSettings: strictSettings),
        .testTarget(
            name: "BasaltServerTests",
            dependencies: [
                "BasaltServer",
                .product(name: "BasaltCore", package: "Basalt"),
                .product(name: "BasaltFormats", package: "Basalt"),
                .product(name: "BasaltBackends", package: "Basalt"),
                .product(name: "BasaltMetal", package: "Basalt"),
                .product(name: "AemiJSONCore", package: "AemiJSON"),
                .product(name: "HTTPCore", package: "AemiHTTP"),
                .product(name: "HTTPServer", package: "AemiHTTP"),
                .product(name: "AemiMCP", package: "AemiMCP")
            ],
            swiftSettings: strictSettings)
    ]
)
