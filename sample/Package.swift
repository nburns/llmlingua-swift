// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LLMLinguaSample",
    platforms: [
        .macOS(.v13),
    ],
    dependencies: [
        .package(path: ".."),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.3.0"),
    ],
    targets: [
        .executableTarget(
            name: "LLMLinguaSample",
            dependencies: [
                .product(name: "LLMLingua", package: "llmlingua-swift"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
    ]
)
