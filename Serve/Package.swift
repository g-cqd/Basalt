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
            revision: "c78245d7034063405df05b510c055435d3349bca"),
        .package(
            url: "https://github.com/g-cqd/AemiJSON.git",
            revision: "b84651921105bd24c3e9b820f7641c8bc351706b"),
        .package(
            url: "https://github.com/g-cqd/AemiHTTP.git",
            revision: "163c96962b1279ad7e2ef3ed36eca19aca4e7ec4"),
        .package(
            url: "https://github.com/g-cqd/AemiMCP.git",
            revision: "32bd1099a6a3cb8d0cd2bd1b7bea936d614e597c")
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
