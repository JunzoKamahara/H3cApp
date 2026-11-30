// swift-tools-version:5.9
// H3 Prompt Studio (provisional name): the helper app that rewrites short
// requests into prompts for H3cApp (plans/PROMPT_PLAN.ja.md). A package of
// its own: H3cApp's package (native/H3Spike) and its signed build do not
// depend on it. Build with a scratch path outside this synced folder:
//   swift build --package-path native/PromptStudio --scratch-path ~/H3cApp-models/prompt-h1/build
import PackageDescription

let package = Package(
    name: "PromptStudio",
    platforms: [.macOS("15.0")],
    products: [
        .executable(name: "PromptStudio", targets: ["PromptStudioApp"]),
    ],
    targets: [
        // Data, templates, the prompt checks, the plan store. No UI, no I/O
        // beyond its own files.
        .target(name: "StudioCore", resources: [.process("Resources")],
                swiftSettings: [.enableUpcomingFeature("BareSlashRegexLiterals")]),
        // Where text comes from: a mock, an OpenAI-compatible server, the
        // native worker (h3_llm_worker).
        .target(name: "LLMProviders", dependencies: ["StudioCore"]),
        // The Qwen models H3cApp's light text encoders keep, found and
        // checked read-only.
        .target(name: "SharedModels", dependencies: ["StudioCore"]),
        .executableTarget(name: "PromptStudioApp",
                          dependencies: ["StudioCore", "LLMProviders", "SharedModels"]),
        .testTarget(name: "StudioCoreTests", dependencies: ["StudioCore"]),
        .testTarget(name: "LLMProvidersTests", dependencies: ["LLMProviders", "SharedModels", "StudioCore"]),
    ]
)
