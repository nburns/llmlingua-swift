// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LLMLingua",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(name: "LLMLingua", targets: ["LLMLingua"]),
        .plugin(name: "DownloadModel", targets: ["DownloadModel"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.3.0"),
        .package(url: "https://github.com/apple/swift-docc-plugin", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "LLMLingua",
            resources: [
                .copy("Resources/vocab.txt"),
            ]
        ),
        .executableTarget(
            name: "CompareCLI",
            dependencies: [
                "LLMLingua",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .testTarget(
            name: "CompressorTests",
            dependencies: ["LLMLingua"]
        ),
        .plugin(
            name: "DownloadModel",
            capability: .command(
                intent: .custom(
                    verb: "download-model",
                    description: "Download the pre-converted LLMLingua CoreML model from GitHub Releases."
                ),
                permissions: [
                    .allowNetworkConnections(
                        scope: .all(ports: [443, 80]),
                        reason: "Download the LLMLingua CoreML model from GitHub Releases."
                    ),
                    .writeToPackageDirectory(
                        reason: "Save the downloaded model to the Model/ directory."
                    ),
                ]
            )
        ),
    ]
)
