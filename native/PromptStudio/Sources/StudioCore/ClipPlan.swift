import Foundation

/// How a clip meets the one before (5.2). H3cApp v0.13.1 continues by
/// default (the last 22 frames carry over); a clip with its own first frame
/// starts afresh and joins with a cut.
public enum ClipConnection: String, Codable, CaseIterable, Sendable {
    case continuation, cut
}

/// One clip of a plan.
public struct ClipSpec: Codable, Identifiable, Equatable, Sendable {
    public var id: UUID
    public var title: String
    public var seconds: Int
    public var connection: ClipConnection
    /// A cut starts from this picture (an absolute path); nil is unresolved.
    public var firstFramePath: String?
    /// The characters seen in this clip (ids of the bible's cast): only
    /// their looks go in front of this clip's prompt (A.24).
    public var cast: [UUID]
    /// The clip's own instruction, added after the common prompt.
    public var prompt: String
    /// Changed upstream since this clip was written or made (5.5).
    public var stale: Bool

    public init(id: UUID = UUID(), title: String = "", seconds: Int = 5,
                connection: ClipConnection = .continuation, firstFramePath: String? = nil,
                cast: [UUID] = [], prompt: String = "", stale: Bool = false) {
        self.id = id
        self.title = title
        self.seconds = seconds
        self.connection = connection
        self.firstFramePath = firstFramePath
        self.cast = cast
        self.prompt = prompt
        self.stale = stale
    }

    enum CodingKeys: String, CodingKey { case id, title, seconds, connection, firstFramePath, cast, prompt, stale }

    /// A file of schema 1 has no cast.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(id: try c.decode(UUID.self, forKey: .id), title: try c.decode(String.self, forKey: .title),
                  seconds: try c.decode(Int.self, forKey: .seconds),
                  connection: try c.decode(ClipConnection.self, forKey: .connection),
                  firstFramePath: try c.decodeIfPresent(String.self, forKey: .firstFramePath),
                  cast: try c.decodeIfPresent([UUID].self, forKey: .cast) ?? [],
                  prompt: try c.decode(String.self, forKey: .prompt), stale: try c.decode(Bool.self, forKey: .stale))
    }
}

/// One person, creature or robot of the story, and how they look (A.24).
public struct ClipCharacter: Codable, Identifiable, Equatable, Sendable {
    public var id: UUID
    /// The short English words the clip prompts use for them ("snowman").
    public var name: String
    /// One sentence on how they look; it goes in front of every clip they are in.
    public var looks: String
    public init(id: UUID = UUID(), name: String = "", looks: String = "") {
        self.id = id
        self.name = name
        self.looks = looks
    }
}

/// The settings that hold for the whole story (5.1, Project Bible).
public struct ClipBible: Codable, Equatable, Sendable {
    public var style: String
    /// Everyone's looks as one text that goes in front of every clip: plans
    /// of schema 1 (v6 and before), and a writer that did not list the
    /// characters one by one. Empty when `cast` holds them.
    public var characters: String
    /// The characters one by one; each clip names the ones it shows (A.24).
    public var cast: [ClipCharacter]
    public var setting: String
    public var sound: String
    public init(style: String = "", characters: String = "", cast: [ClipCharacter] = [], setting: String = "",
                sound: String = "") {
        self.style = style
        self.characters = characters
        self.cast = cast
        self.setting = setting
        self.sound = sound
    }

    enum CodingKeys: String, CodingKey { case style, characters, cast, setting, sound }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(style: try c.decode(String.self, forKey: .style),
                  characters: try c.decode(String.self, forKey: .characters),
                  cast: try c.decodeIfPresent([ClipCharacter].self, forKey: .cast) ?? [],
                  setting: try c.decode(String.self, forKey: .setting), sound: try c.decode(String.self, forKey: .sound))
    }
}

/// A clip plan: a story, its settings, the common prompt and the clips, and
/// what was sent for it. Saved as one file by ClipStore.
public struct ClipProject: Codable, Identifiable, Equatable, Sendable {
    /// 2: the cast, and each clip's characters (A.24).
    public static let currentSchemaVersion = 2

    public var schemaVersion: Int
    public var id: UUID
    public var title: String
    public var story: String
    public var targetSeconds: Int
    public var bible: ClipBible
    /// What every clip starts with (5.4 (b)): the style, and only for a plan
    /// without a cast, everyone's looks (A.24).
    public var commonPrompt: String
    public var clips: [ClipSpec]
    public var targetEncoder: TargetEncoder
    /// How the plan is written; nil in older files (the official way).
    public var method: PromptMethod?
    public var profile: GenerationProfile?
    public var summaryJa: String?
    /// The writer's last plan reply as it came, when it could not be read.
    public var lastRawReply: String?
    public var writer: WriterRecord?
    public var jobs: [JobRecord]?
    public var createdAt: Date
    public var updatedAt: Date

    public init(id: UUID = UUID(), title: String = "", story: String = "", targetSeconds: Int = 15) {
        self.schemaVersion = Self.currentSchemaVersion
        self.id = id
        self.title = title
        self.story = story
        self.targetSeconds = targetSeconds
        self.bible = ClipBible()
        self.commonPrompt = ""
        self.clips = []
        self.targetEncoder = .standard
        self.createdAt = Date()
        self.updatedAt = createdAt
    }

    public var writingMethod: PromptMethod { method ?? .official }

    /// The looks of the characters seen in this clip, in the cast's order.
    public func castText(for clip: ClipSpec) -> String {
        bible.cast.filter { clip.cast.contains($0.id) }
            .map { ClipPlanner.sentence($0.looks) }.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// What goes to H3cApp as the clip's own prompt: the looks of its
    /// characters, then what happens in it (A.24).
    public func clipText(for clip: ClipSpec) -> String {
        let own = clip.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let cast = castText(for: clip)
        if own.isEmpty { return cast }
        return cast.isEmpty ? own : cast + " " + own
    }

    /// What H3cApp reads for each clip: the common prompt, a blank line, the
    /// clip's own (chainClipPrompt, ChainGeneration.swift:66). This is what
    /// the screen shows as each clip's prompt (5.4).
    public func sentPrompt(for clip: ClipSpec) -> String {
        let common = commonPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let own = clipText(for: clip)
        if common.isEmpty { return own }
        if own.isEmpty { return common }
        return common + "\n\n" + own
    }

    /// Marks the clips after `index` that continue from it, and any clip
    /// when the common prompt or settings change (5.5).
    public mutating func markStale(after index: Int) {
        var cursor = index + 1
        while cursor < clips.count && clips[cursor].connection == .continuation {
            clips[cursor].stale = true
            cursor += 1
        }
    }
}

/// The length arithmetic of H3cApp's chains (5.3): each clip's frames are
/// rounded up to 5 + 17k at 24 fps; a continuation overlaps 22 frames, a
/// cut none.
public enum ClipMath {
    public static let fps = 24
    public static let overlap = 22

    public static func frames(seconds: Int) -> Int {
        5 + 17 * Int((Double(24 * seconds - 5) / 17).rounded(.up))
    }

    /// The frame at which each clip starts in the joined video.
    public static func starts(_ clips: [ClipSpec]) -> [Int] {
        var starts: [Int] = []
        var cursor = 0
        for (index, clip) in clips.enumerated() {
            if index > 0 {
                cursor += frames(seconds: clips[index - 1].seconds)
                if clip.connection == .continuation { cursor -= overlap }
            }
            starts.append(cursor)
        }
        return starts
    }

    public static func totalFrames(_ clips: [ClipSpec]) -> Int {
        guard let last = clips.last, let start = starts(clips).last else { return 0 }
        return start + frames(seconds: last.seconds)
    }

    public static func totalSeconds(_ clips: [ClipSpec]) -> Double {
        Double(totalFrames(clips)) / Double(fps)
    }
}

/// What H3cApp can be asked for with a plan, and the request (7.3, 5.2).
public enum ClipRequest {
    /// Why the plan cannot go to H3cApp as one custom-clip chain.
    public static func problems(_ project: ClipProject, _ profile: GenerationProfile,
                                _ environment: H3Environment) -> [String] {
        var problems: [String] = []
        if project.clips.isEmpty { problems.append("クリップがありません") }
        if project.targetEncoder != .standard {
            problems.append("軽量のテキストエンコーダ（\(project.targetEncoder.rawValue)）は、つなげて生成・カスタムクリップに使えません。標準のエンコーダのあるモデルで生成するか、クリップを 1 本ずつ別の動画として生成するか、プランを保存しておいてください")
        }
        for (index, clip) in project.clips.enumerated() {
            if !(3...15).contains(clip.seconds) { problems.append("クリップ \(index + 1): 長さは 3〜15 秒です") }
            if project.sentPrompt(for: clip).isEmpty { problems.append("クリップ \(index + 1): プロンプトがありません") }
            if index > 0 && clip.connection == .cut {
                if let path = clip.firstFramePath {
                    if !FileManager.default.fileExists(atPath: path) {
                        problems.append("クリップ \(index + 1): 最初の画像が見つかりません（\(path)）")
                    }
                } else {
                    problems.append("クリップ \(index + 1): カットには最初の画像が要ります（未解決）")
                }
            }
        }
        if !environment.engineReady { problems.append("H3cApp のエンジンの準備ができていません") }
        if environment.generating { problems.append("H3cApp が別の生成をしています") }
        if environment.projectUntitled || environment.projectPath == nil {
            problems.append("生成先の名前付きのプロジェクトが開いていません")
        }
        if let model = environment.videoModel {
            if project.targetEncoder == .standard && !model.hasStandardEncoder {
                problems.append("動画モデル「\(model.name)」には標準のテキストエンコーダ（32B）がありません。つなげて生成には標準のエンコーダが要ります")
            }
            if let choices = model.stepChoices, !choices.contains(profile.steps) {
                problems.append("このモデルのステップ数は \(choices.map(String.init).joined(separator: "・")) のどれかです")
            } else if model.stepChoices == nil && !model.stepRange.contains(profile.steps) {
                problems.append("ステップ数は \(model.stepRange.lowerBound)〜\(model.stepRange.upperBound) です")
            }
        } else {
            problems.append("H3cApp に使用中の動画モデルがありません")
        }
        if !H3RequestCompiler.validSize(profile.sizeProfile) { problems.append("大きさ「\(profile.sizeProfile)」は使えません") }
        return problems
    }

    /// One POST /api/generate body for the whole chain: the common prompt
    /// at the top, every clip in "clips". A cut clip starts from its own
    /// picture ("images": "frames"); a continuation keeps the default. Clips
    /// make their own sound ("audio": "none" is no lip sync, not silence).
    public static func body(_ project: ClipProject, _ profile: GenerationProfile, seed: UInt64) -> String {
        let clips: [[String: Any]] = project.clips.enumerated().map { index, clip in
            var item: [String: Any] = ["seconds": clip.seconds, "prompt": project.clipText(for: clip)]
            if index > 0 {
                item["audio"] = "none"
                if clip.connection == .cut, let path = clip.firstFramePath {
                    item["images"] = "frames"
                    item["first_frame_path"] = path
                } else {
                    item["images"] = "same"
                }
            }
            return item
        }
        let body: [String: Any] = ["kind": "video", "text_encoder": project.targetEncoder.rawValue,
                                   "prompt": project.commonPrompt, "size_profile": profile.sizeProfile,
                                   "steps": profile.steps, "seed": String(seed), "speed_mode": "quality",
                                   "reuse": profile.reuse, "loras": [Any](), "count": 1, "clips": clips]
        let data = try! JSONSerialization.data(withJSONObject: body, options: [.sortedKeys, .withoutEscapingSlashes])
        return String(decoding: data, as: UTF8.self)
    }

    /// With a light encoder: each clip as a video of its own (5.2 (b)): no
    /// continuation, no cut, no join; the sent prompt is the clip's whole one.
    public static func independentItems(_ project: ClipProject) -> [PromptItem] {
        project.clips.map { clip in
            var item = PromptItem(title: clip.title, kind: .video, mode: .t2va, seconds: clip.seconds,
                                  original: clip.prompt, level: .original, targetEncoder: project.targetEncoder)
            item.accepted = AcceptedPrompt(text: project.sentPrompt(for: clip), fromCandidate: nil)
            return item
        }
    }

    /// The storyboard file (version 2) H3cApp's custom-clip editor reads
    /// (StoryboardFile in ClipPrompts.swift): the plan goes to the form
    /// without starting anything and without a new API (2.4).
    /// H3cApp's StoryboardFile, written with JSONEncoder as H3cApp writes
    /// it (so 5.17 stays 5.17).
    struct StoryboardFile: Encodable {
        struct Clip: Encodable {
            var clip: Int
            var start: Double
            var seconds: Double
            var prompt: String
            var images: String?
            var firstFrame: String?
            var audio: String?
        }
        var version = 2
        var prompt: String
        var clips: [Clip]
    }

    public static func storyboard(_ project: ClipProject) -> Data {
        let starts = ClipMath.starts(project.clips)
        let clips = project.clips.enumerated().map { index, clip -> StoryboardFile.Clip in
            var item = StoryboardFile.Clip(
                clip: index + 1,
                start: (Double(starts[index]) / 24 * 100).rounded() / 100,
                seconds: (Double(ClipMath.frames(seconds: clip.seconds)) / 24 * 100).rounded() / 100,
                prompt: project.clipText(for: clip))
            if index > 0 {
                item.audio = "none"
                if clip.connection == .cut, let path = clip.firstFramePath {
                    item.images = "frames"
                    item.firstFrame = path
                } else {
                    item.images = "same"
                }
            }
            return item
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try! encoder.encode(StoryboardFile(prompt: project.commonPrompt, clips: clips))
    }
}
