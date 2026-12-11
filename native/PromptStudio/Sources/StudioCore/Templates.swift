import CryptoKit
import Foundation

/// An instruction for the writer: its text, the keys it asks for, and a
/// hash that goes into every candidate made with it (6, PromptRevision).
public struct PromptTemplate: Sendable {
    public let id: String
    public let version: String
    public let systemText: String
    public let keys: [String]

    public var hash: String {
        SHA256.hash(data: Data(systemText.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}

public enum Templates {
    /// The reply rule local_write.py adds (tools/prompt_l0), word for word,
    /// so the app's video prompts are the ones measured in L0 and L2.
    static func jsonRule(_ keys: [String]) -> String {
        let quoted = keys.map { "\"\($0)\"" }
        let list = quoted.count > 1
            ? quoted.dropLast().joined(separator: ", ") + " and " + quoted.last!
            : quoted.joined()
        let count = ["zero", "one", "two", "three", "four", "five"][min(keys.count, 5)]
        return "\n## How to reply\n\nReply with one JSON object and nothing else: no Markdown fence, no text before or after it. It has exactly these \(count) keys, each a string: \(keys.count == 4 ? quoted.joined(separator: ", ") : list).\n"
    }

    static func resource(_ name: String) -> String {
        guard let url = Bundle.module.url(forResource: name, withExtension: "md"),
              let text = try? String(contentsOf: url, encoding: .utf8) else {
            preconditionFailure("missing template resource \(name).md")
        }
        return text
    }

    public static let videoKeys = ["integrated_multimodal_description", "overall_soundscape",
                                   "non_diegetic_music", "summary_ja"]
    public static let imageKeys = ["expanded_caption", "aspect_ratio", "summary_ja"]
    public static let translationKeys = ["english", "summary_ja"]

    /// Phase 0's short instruction and its addendum (enhance.system_text
    /// with "short"), then the reply rule.
    public static let video: PromptTemplate = {
        let base = resource("video_short_instruction")
        let addendum = resource("video_addendum")
        let text = trimTrailing(base) + "\n\n" + addendum + jsonRule(videoKeys)
        return PromptTemplate(id: "video-context-ir-short", version: "1", systemText: text, keys: videoKeys)
    }()

    /// The same instruction with the concise style after Ryko's notes
    /// (video_ryko.md, written for this app) before the reply rule.
    public static let videoRyko: PromptTemplate = {
        let base = resource("video_short_instruction")
        let addendum = resource("video_addendum")
        let style = resource("video_ryko")
        let text = trimTrailing(base) + "\n\n" + trimTrailing(addendum) + "\n\n" + style + jsonRule(videoKeys)
        return PromptTemplate(id: "video-context-ir-short-ryko", version: "1", systemText: text, keys: videoKeys)
    }()

    /// Image and translate-only: version 2 of tools/prompt_h1/templates (the
    /// better of three measured with the 4B, docs/plans/PROMPT_PLAN.ja.md A.12).
    public static let image: PromptTemplate = {
        let text = resource("image_instruction") + jsonRule(imageKeys)
        return PromptTemplate(id: "image-caption", version: "2", systemText: text, keys: imageKeys)
    }()

    public static let translation: PromptTemplate = {
        let text = resource("translate_instruction") + jsonRule(translationKeys)
        return PromptTemplate(id: "translate", version: "2", systemText: text, keys: translationKeys)
    }()

    public static func template(for item: PromptItem) -> PromptTemplate {
        if item.level == .translateOnly { return translation }
        guard item.kind == .video else { return image }
        return item.writingMethod == .ryko ? videoRyko : video
    }

    /// The user message (enhance.user_text for video).
    public static func userText(for item: PromptItem) -> String {
        if item.level == .translateOnly {
            return "The user's text:\n\(item.original)"
        }
        switch item.kind {
        case .video:
            return "mode: \(item.mode.rawValue)\nclip length: \(item.seconds) seconds\nlevel: \(item.level.instructionName)\n\nThe user's text:\n\(item.original)"
        case .image:
            return "level: \(item.level.instructionName)\n\nThe user's text:\n\(item.original)"
        }
    }

    static func trimTrailing(_ text: String) -> String {
        var result = text
        while let last = result.last, last.isWhitespace { result.removeLast() }
        return result
    }
}
