// swift-tools-version:5.9
import Foundation
import PackageDescription

// Resolve the h3.c engine repo root (two levels up from this package: native/H3Spike -> native -> repo root)
// so the linker flags below work regardless of which directory `swift build` is invoked from.
let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let repoRoot = packageDir.deletingLastPathComponent().deletingLastPathComponent().path

// Optional, opt-in: when CCV_DIR is set (matching the same env var the
// top-level Makefile reads - see tools/ccv_eval/README.md), link in the
// experimental H3_ATTENTION_BACKEND=ccv_dense path. Unset (the default),
// this package builds exactly as before - `swift build` doesn't read
// CCV_DIR from the shell unless told to (SwiftPM only forwards variables
// SwiftPM itself defines), so pass it explicitly:
// `CCV_DIR=/path swift build -c release` (after `make libh3.a CCV_DIR=/path`
// at the repo root at least once, which also builds the .o referenced
// below as an order-only prerequisite).
//
// The backend's own object file (h3_gpu_ccv_attention.o) is referenced
// directly here rather than through libh3.a: it isn't part of that archive
// on purpose (see the Makefile's comment) since nothing references its
// symbols directly - it self-registers via a static constructor - and a
// static archive only links in a member that resolves some other object's
// undefined symbol, so archived it would be silently dropped by `-lh3`. A
// loose object file passed directly to the linker is always included.
let ccvDir = ProcessInfo.processInfo.environment["CCV_DIR"]
var h3LinkerSettings: [LinkerSetting] = [
    .unsafeFlags(["-L\(repoRoot)/build", "-lh3upscale", "-lh3", "-licucore"]),
    .linkedFramework("Foundation"),
    .linkedFramework("Metal"),
    .linkedFramework("MetalPerformanceShaders"),
    .linkedFramework("MetalPerformanceShadersGraph"),
    .linkedFramework("Accelerate"),
    .linkedFramework("AVFoundation"),
    .linkedFramework("CoreMedia"),
    .linkedFramework("CoreVideo"),
    .linkedFramework("CoreAudio"),
    .linkedFramework("CoreGraphics"),
    .linkedFramework("ImageIO"),
]
if let ccvDir {
    h3LinkerSettings.append(.unsafeFlags([
        "\(repoRoot)/build/obj/h3_gpu_ccv_attention.o",
        "\(ccvDir)/lib/libccv.a", "-lblas", "-lc++",
    ]))
    h3LinkerSettings.append(.linkedFramework("CoreML"))
    h3LinkerSettings.append(.linkedFramework("IOSurface"))
    h3LinkerSettings.append(.linkedFramework("QuartzCore"))
}

let package = Package(
    name: "H3Spike",
    platforms: [.macOS("15.0")],
    // App updates (docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md section 6).
    // Pinned: the update UI is written against this version's SPUUserDriver
    // and appcast parsing. Only the app links it, not the engine or the CLIs.
    dependencies: [
        .package(url: "https://github.com/sparkle-project/Sparkle", exact: "2.10.1"),
    ],
    targets: [
        .target(
            name: "CH3",
            path: "Sources/CH3"
        ),
        .target(
            name: "H3Engine",
            dependencies: ["CH3"],
            path: "Sources/H3Engine"
        ),
        // The upscalers' Swift wrappers (SwiftVR, SeedVR2, the latent upscaler):
        // apart from the generation engine's, as libh3upscale.a is from libh3.a.
        .target(
            name: "H3Upscale",
            dependencies: ["CH3"],
            path: "Sources/H3Upscale"
        ),
        .executableTarget(
            name: "H3Spike",
            dependencies: ["CH3"],
            path: "Sources/H3Spike",
            linkerSettings: h3LinkerSettings
        ),
        // Uploaded images (GitHub issue #18): what the app and the isolated
        // image decoder say to each other, and the decoding itself - linked
        // into the decoder service and the tests, never into the app.
        .target(
            name: "H3UploadWire",
            path: "Sources/H3UploadWire"
        ),
        .target(
            name: "H3UploadDecoding",
            dependencies: ["H3UploadWire"],
            path: "Sources/H3UploadDecoding"
        ),
        // The decoder itself: an XPC service package_app.sh puts in
        // Contents/XPCServices, sandboxed (Packaging/ImageDecoder.entitlements).
        .executableTarget(
            name: "H3cAppImageDecoder",
            dependencies: ["H3UploadWire", "H3UploadDecoding"],
            path: "Sources/H3cAppImageDecoder"
        ),
        .executableTarget(
            name: "H3cApp",
            dependencies: [
                "H3Engine", "H3Upscale", "H3UploadWire",
                .product(name: "Sparkle", package: "Sparkle"),
            ],
            path: "Sources/H3cApp",
            // package_app.sh puts Sparkle.framework in Contents/Frameworks.
            linkerSettings: h3LinkerSettings + [
                .unsafeFlags(["-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks"]),
            ]
        ),
        // Run with CFFIXED_USER_HOME set to an empty folder: the tests
        // make the app's models, which use its Application Support folder
        // (tools/image_shared_text_encoder/README.md).
        .testTarget(
            name: "H3cAppTests",
            dependencies: ["H3cApp", "H3UploadDecoding"],
            path: "Tests/H3cAppTests",
            // Read by path (UploadTestSupport.fixture); make.sh remakes them.
            exclude: ["Fixtures"]
        ),
    ]
)
