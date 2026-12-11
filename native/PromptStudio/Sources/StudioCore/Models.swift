import Foundation

/// What the prompt is for.
public enum GenerationKind: String, Codable, CaseIterable, Sendable {
    case video, image
}

/// How a video starts (docs/plans/PROMPT_PLAN.ja.md 2.1): from text only, from a
/// first picture, or from a first and a last picture.
public enum VideoMode: String, Codable, CaseIterable, Sendable {
    case t2va, i2va, fl2va
}

/// How much the writer may add (4.2). `original` sends the user's text as
/// it is; `translateOnly` translates it and adds nothing.
public enum EnhanceLevel: String, Codable, CaseIterable, Sendable {
    case original, translateOnly, minimal, standard, creative

    /// The word the instructions use for it.
    public var instructionName: String {
        switch self {
        case .original: return "original"
        case .translateOnly: return "translate"
        case .minimal: return "minimal"
        case .standard: return "standard"
        case .creative: return "creative"
        }
    }
}

/// How the writer writes a video prompt or a clip plan: as the official
/// guide describes the format, or in the concise style of Ryko's notes on
/// prompting H3 (the same format and fields, fewer words, positive
/// phrasing, each person introduced once, a spoken line at the start of its
/// shot). Images and plain translation have one way only.
public enum PromptMethod: String, Codable, CaseIterable, Sendable {
    case official, ryko

    public var label: String {
        switch self {
        case .official: return "公式ガイド"
        case .ryko: return "Ryko 方式"
        }
    }
}

/// The text encoder H3cApp will read the prompt with (`text_encoder` of its
/// API, 2.7). It decides how dialogue is written (7.4) and which requests
/// are possible; the writer is chosen apart from it (1.2, item 9).
public enum TargetEncoder: String, Codable, CaseIterable, Sendable {
    case standard = "standard"
    case qwen3vl4b = "qwen3vl-4b"
    case qwen3vl4bFourLayer = "qwen3vl-4b-4layer"
    case qwen3vl2b = "qwen3vl-2b"
    case qwen35_9b = "qwen3.5-9b"
    case qwen35_9bMLX4 = "qwen3.5-9b-mlx4"

    /// Qwen3.5-9B misreads kanji inside dialogue; kana is read right (9.5).
    public var prefersKanaDialogue: Bool {
        self == .qwen35_9b || self == .qwen35_9bMLX4
    }
}

/// The four strings of a video prompt (H3-Context-IR, 2.1) and a summary
/// for the user.
public struct VideoFields: Codable, Equatable, Sendable {
    public var description: String
    public var soundscape: String
    public var music: String
    public var summaryJa: String

    public init(description: String, soundscape: String, music: String, summaryJa: String) {
        self.description = description
        self.soundscape = soundscape
        self.music = music
        self.summaryJa = summaryJa
    }
}

/// An image prompt in the shape of MiniMax-H3-Image-PE's output (2.2).
public struct ImageFields: Codable, Equatable, Sendable {
    public var expandedCaption: String
    public var aspectRatio: String
    public var summaryJa: String

    public init(expandedCaption: String, aspectRatio: String, summaryJa: String) {
        self.expandedCaption = expandedCaption
        self.aspectRatio = aspectRatio
        self.summaryJa = summaryJa
    }
}

/// A faithful translation.
public struct TranslationFields: Codable, Equatable, Sendable {
    public var english: String
    public var summaryJa: String

    public init(english: String, summaryJa: String) {
        self.english = english
        self.summaryJa = summaryJa
    }
}

public enum CandidateFields: Codable, Equatable, Sendable {
    case video(VideoFields)
    case image(ImageFields)
    case translation(TranslationFields)

    public var summaryJa: String {
        switch self {
        case .video(let f): return f.summaryJa
        case .image(let f): return f.summaryJa
        case .translation(let f): return f.summaryJa
        }
    }
}

/// Which writer made a candidate, to reproduce it.
public struct WriterRecord: Codable, Equatable, Sendable {
    public var provider: String       // "mock", "worker", "openai-compatible"
    public var model: String          // a name or a model folder
    public var revision: String?      // the model's pinned revision, when known
    public var temperature: Double
    public var topP: Double
    public var topK: Int
    public var seed: UInt64

    public init(provider: String, model: String, revision: String? = nil,
                temperature: Double, topP: Double, topK: Int, seed: UInt64) {
        self.provider = provider
        self.model = model
        self.revision = revision
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.seed = seed
    }
}

/// One proposal from a writer. Never changed after it is made; accepting it
/// copies its text.
public struct PromptCandidate: Codable, Identifiable, Equatable, Sendable {
    public var id: UUID
    public var createdAt: Date
    public var level: EnhanceLevel
    public var templateID: String
    public var templateHash: String
    public var writer: WriterRecord?
    /// The parsed strings, or nil when the reply could not be read.
    public var fields: CandidateFields?
    /// The prompt as H3cApp will read it, put together by the app.
    public var text: String?
    public var failedChecks: [String]
    /// What the writer replied, as it came, for a reply that failed.
    public var rawReply: String?
    public var error: String?
    public var seconds: Double?
    /// What the app changed in the writer's strings before checking them
    /// ("alignment_line_removed", "quotes_normalized"); nil in older files.
    public var cleanups: [String]?

    public init(id: UUID = UUID(), createdAt: Date = Date(), level: EnhanceLevel,
                templateID: String, templateHash: String, writer: WriterRecord?,
                fields: CandidateFields?, text: String?, failedChecks: [String],
                rawReply: String? = nil, error: String? = nil, seconds: Double? = nil,
                cleanups: [String]? = nil) {
        self.id = id
        self.createdAt = createdAt
        self.level = level
        self.templateID = templateID
        self.templateHash = templateHash
        self.writer = writer
        self.fields = fields
        self.text = text
        self.failedChecks = failedChecks
        self.rawReply = rawReply
        self.error = error
        self.seconds = seconds
        self.cleanups = cleanups
    }

    public var isUsable: Bool { text != nil && error == nil }
}

/// The prompt the user settled on: fixed until the user changes it (1.2,
/// item 5). Re-writing makes new candidates and never touches it.
public struct AcceptedPrompt: Codable, Equatable, Sendable {
    public var text: String
    public var fromCandidate: UUID?
    public var editedByUser: Bool
    public var acceptedAt: Date

    public init(text: String, fromCandidate: UUID?, editedByUser: Bool = false,
                acceptedAt: Date = Date()) {
        self.text = text
        self.fromCandidate = fromCandidate
        self.editedByUser = editedByUser
        self.acceptedAt = acceptedAt
    }
}

/// One prompt being worked on: the user's text, the writer's candidates,
/// the accepted one. Saved as one file by PlanStore.
public struct PromptItem: Codable, Identifiable, Equatable, Sendable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var id: UUID
    public var title: String
    public var kind: GenerationKind
    public var mode: VideoMode
    public var seconds: Int
    public var original: String
    public var level: EnhanceLevel
    public var targetEncoder: TargetEncoder
    /// How a video prompt is written; nil in older files (the official way).
    public var method: PromptMethod?
    public var candidates: [PromptCandidate]
    public var accepted: AcceptedPrompt?
    /// The settings for H3cApp and what was sent (H2); nil in older files.
    public var profile: GenerationProfile?
    public var jobs: [JobRecord]?
    public var createdAt: Date
    public var updatedAt: Date

    public init(id: UUID = UUID(), title: String = "", kind: GenerationKind = .video,
                mode: VideoMode = .t2va, seconds: Int = 5, original: String = "",
                level: EnhanceLevel = .standard, targetEncoder: TargetEncoder = .standard) {
        self.schemaVersion = Self.currentSchemaVersion
        self.id = id
        self.title = title
        self.kind = kind
        self.mode = mode
        self.seconds = seconds
        self.original = original
        self.level = level
        self.targetEncoder = targetEncoder
        self.candidates = []
        self.accepted = nil
        self.createdAt = Date()
        self.updatedAt = self.createdAt
    }

    public var writingMethod: PromptMethod { method ?? .official }

    /// What goes to H3cApp: the accepted text as the target encoder should
    /// read it. Kana dialogue for Qwen3.5-9B is not written yet (H2); until
    /// then the accepted text goes as it is and `renderNote` says so.
    public var rendered: String? { accepted?.text }

    public var renderNote: String? {
        guard accepted != nil, targetEncoder.prefersKanaDialogue,
              accepted.map({ VideoChecks.spokenLines(in: $0.text).contains { VideoChecks.containsKanji($0) } }) == true
        else { return nil }
        return "Qwen3.5-9B は台詞の中の漢字を読み違えることがあります。台詞をかなに開く処理はまだありません。"
    }
}
