// swift-tools-version:5.9
import Foundation
import PackageDescription

// Absolute path to the vendored ONNX Runtime (relative -L paths are not
// resolved by the linker).
let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().path
let ortLibDir = "\(packageDir)/../vendor/onnxruntime-osx-arm64-1.32.0/lib"

let package = Package(
    name: "SecretOut",
    platforms: [.macOS(.v14)],
    targets: [
        // System library shim for the vendored ONNX Runtime C API.
        .systemLibrary(
            name: "COnnxRuntime",
            path: "Sources/COnnxRuntime"
        ),
        .target(
            name: "SecretOutCore",
            dependencies: ["COnnxRuntime"],
            path: "Sources/SecretOutCore",
            linkerSettings: [
                .unsafeFlags([
                    "-L", ortLibDir,
                    "-lonnxruntime",
                    "-Xlinker", "-rpath", "-Xlinker", "@executable_path",
                ])
            ]
        ),
        .executableTarget(
            name: "secretout-cli",
            dependencies: ["SecretOutCore"],
            path: "Sources/SecretOutCLI"
        ),
        .executableTarget(
            name: "SecretOut",
            dependencies: ["SecretOutCore"],
            path: "Sources/SecretOutApp"
        ),
    ]
)
