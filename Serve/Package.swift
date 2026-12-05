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
            revision: "03770724341abae41da27333f0c0786962fd7040"),
        .package(
            url: "https://github.com/g-cqd/AemiJSON.git",
            revision: "7b21c68d545fb2d4b6f5a4d07865570293119f6f"),
        .package(
            url: "https://github.com/g-cqd/AemiHTTP.git",
            revision: "a302c841bd019734c43ea33aa113c00ff21a99c2"),
        .package(
            url: "https://github.com/g-cqd/AemiMCP.git",
            revision: "fc41eb11efd9e973b0a34cda93dab1cdf4e13788")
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
