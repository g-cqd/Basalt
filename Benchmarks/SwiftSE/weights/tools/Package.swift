// swift-tools-version: 6.2
// Command-line helpers for the weight-editing tools, built against this checkout of Basalt:
// `refdump` dequantises tensors with Basalt (the reference for the numpy decoders) and `applyedit` writes an edited
// GGUF through `GGUFWriter`.
import PackageDescription

let basalt: [Target.Dependency] = [
    .product(name: "BasaltCore", package: "Basalt"), .product(name: "BasaltFormats", package: "Basalt")
]
let package = Package(
    name: "SwiftSEWeightTools",
    platforms: [.macOS("27.0")],
    dependencies: [.package(path: "../../../..")],
    targets: [
        .executableTarget(name: "refdump", dependencies: basalt),
        .executableTarget(name: "applyedit", dependencies: basalt)
    ])
