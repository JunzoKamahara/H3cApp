import AppKit
import Foundation
import H3Engine

// A project is a folder (by default ~/Movies/H3cApp/<name>) that keeps
// everything needed to make its videos again:
//
//   project.json                       the form: prompt, settings, references
//   references/                        copies of the images/videos/audio used
//   20261004-153012_seed123.mp4        each generated video, kept until the
//   20261004-153012_seed123.json       user deletes it, with the full request
//
// Paths inside the folder are stored relative to it, so a project can be
// moved or copied as a whole. Without an open project the app behaves as
// before: the result is a temp file that the next generation replaces.

/// Everything the form holds that affects the output - enough to make the
/// same video again (with the seed pinned).
struct ProjectDraft: Codable, Equatable {
    struct Reference: Codable, Equatable {
        var kind: String
        var path: String
        /// RefMods only (absent for the other kinds and in older projects):
        /// the strength (nil = 1) and the bundle member (nil = a
        /// single-latent file).
        var strength: Float? = nil
        var member: Int? = nil
        /// Videos only: their sound is a reference too (nil = it is not).
        var sound: Bool? = nil

        init(kind: String, path: String, strength: Float? = nil, member: Int? = nil, sound: Bool? = nil) {
            self.kind = kind
            self.path = path
            self.strength = strength
            self.member = member
            self.sound = sound
        }

        /// The record of a form reference, with its path passed through
        /// `stored` (ProjectFiles.stored when written into a project).
        init(_ input: H3ReferenceInput, stored: (String) -> String = { $0 }) {
            kind = input.kind.storedName
            path = stored(input.path)
            strength = input.kind == .refmod && input.strength != 1 ? input.strength : nil
            member = input.kind == .refmod && input.member >= 0 ? Int(input.member) : nil
            sound = input.kind == .video && input.includeEmbeddedAudio ? true : nil
        }

        /// The member as the engine takes it (-1 = none). project.json can
        /// be edited by hand, so a number outside Int32 - no bundle has that
        /// many members - counts as absent rather than trapping.
        var engineMember: Int32 {
            member.flatMap { Int32(exactly: $0) } ?? -1
        }

        /// Back into a form reference; nil for a kind this build does not
        /// know (a record from a newer version).
        func input(resolve: (String) -> String = { $0 }) -> H3ReferenceInput? {
            guard let kind = H3ReferenceKind(storedName: kind) else { return nil }
            return H3ReferenceInput(kind: kind, path: resolve(path), includeEmbeddedAudio: kind == .video && sound == true,
                                    strength: strength ?? 1, member: engineMember)
        }

        func mappingPath(_ map: (String) -> String) -> Reference {
            var copy = self
            copy.path = map(path)
            return copy
        }
    }

    var prompt: String
    var creationMethod: String
    var imageInputMode: String
    var firstFrame: String?
    var lastFrame: String?
    var references: [Reference]
    var sizeProfile: String
    var seconds: Int
    var steps: Int
    var denoiseReuse: Int
    var computeMode: String
    var speedMode: String
    var fastAttention: Bool
    var ditLayers: Int
    var seedFixed: Bool
    var seed: String
    var loras: [SettingsPreset.LoRA]
    /// Lip sync: the audio file held as the soundtrack, and where in it
    /// the video starts (seconds). Absent in drafts from before 0.5.
    var forcedAudio: String? = nil
    var forcedAudioOffset: Double? = nil
    /// "hyperflow" for a video made by HyperFlow H3 Flash (H3ModelFamily);
    /// absent for plain MiniMax H3 and in drafts from before 0.8.
    var modelFamily: String? = nil
    /// The project video this one continues, and how many of its last
    /// frames were carried over. Absent in drafts from before 0.5.
    var continueFrom: String? = nil
    var continueFrames: Int? = nil
    /// つなげて生成: the length is made by joining clips of
    /// chainClipFrames frames (ChainGeneration.swift).
    var chained: Bool? = nil
    var chainClipFrames: Int? = nil
    /// つなげて生成: what each clip adds to the prompt, in plan order (an
    /// empty one makes that clip from the prompt alone). Absent without any.
    var clipPrompts: [String]? = nil
    /// つなげて生成 with reference images: whether each clip uses them, in
    /// plan order (missing ones do). Absent while every clip does.
    var clipReferences: [Bool]? = nil
    /// カスタムクリップ (CustomClips.swift): the length is made of these
    /// clips (while chainCustom); kept when switching back to a length.
    var chainCustom: Bool? = nil
    var customClips: [ChainClipSpec]? = nil
    /// 注意の計算 = Sol-Attn, with its threshold (SolStrength.tau). Absent
    /// otherwise and in drafts from before Sol-Attn (fastAttention says
    /// whether 高速 was chosen).
    var solTau: Double? = nil
    /// The text encoder (TextEncoderChoice.rawValue) when not H3's own.
    /// Absent otherwise and in drafts from before the light encoders.
    var textEncoder: String? = nil
    /// DitLayerOrder.storedValue: nil for HyperFlow's order (and in drafts
    /// from before the choice).
    var ditLayerOrder: String? = nil
    /// 参照を圧縮（実験的）: true when it was on. Absent otherwise and in
    /// drafts from before it.
    var codecopsd: Bool? = nil
    /// The same switch under Pika-H3-Flex, kept apart so a choice made for
    /// plain H3 never turns it on there: true when it was on. Absent
    /// otherwise and in drafts from before it (off).
    var codecopsdPika: Bool? = nil
    /// 参照補正（実験的）, Pika-H3-Flex only: true when it was on.
    var codecopsdCorrection: Bool? = nil

    /// The draft with every path in customClips passed through `map`.
    func mappingClipPaths(_ map: (String) -> String) -> ProjectDraft {
        var draft = self
        draft.customClips = customClips?.map { $0.mappingPaths(map) }
        return draft
    }

    /// The input files the draft names (those copied into a project), as
    /// applyDraft puts them in the form: relative ones against `projectURL`.
    func inputPaths(in projectURL: URL) -> [String] {
        ([firstFrame, lastFrame, forcedAudio].compactMap { $0 } + references.map(\.path)
            + (customClips ?? []).flatMap(\.paths)).map { ProjectFiles.resolved($0, in: projectURL) }
    }
}

/// project.json
struct ProjectFile: Codable {
    var version = 1
    var name: String
    var createdAt: Date
    var updatedAt: Date
    var batchCount: Int
    var draft: ProjectDraft
    /// A window's 無題のプロジェクト until it is saved under a name. Absent
    /// in named projects. `untitled` is what versions up to 0.9 wrote, for
    /// projects in ProjectStore.legacyUntitledDirectory; those versions
    /// delete an untitled project that holds no video, so one made since
    /// images (which may hold only images) says so as `untitledProject`
    /// instead, in ProjectStore.untitledDirectory, and they leave it alone.
    var untitled: Bool? = nil
    var untitledProject: Bool? = nil
    /// What the composer was making (GenerationKind); absent: videos.
    var generationKind: String? = nil
    /// The image side of the form. Absent in projects from before images.
    var imageDraft: ImageDraft? = nil

    var isUntitled: Bool { untitled == true || untitledProject == true }
}

/// The .json next to each generated video: the request exactly as it ran.
struct ProjectVideoRecord: Codable {
    var version = 1
    var video: String
    var completedAt: Date
    var seed: String
    var seedWasRandom: Bool
    var generationSeconds: Double
    var actualFrameCount: Int
    var fps: Int
    var effectiveDenoiseReuse: Int
    var ccvAttentionCalls: Int
    var ccvAttentionDirectCalls: Int
    var deviceLine: String
    var appVersion: String
    /// The form as it ran, with this video's seed pinned.
    var draft: ProjectDraft
    /// Set only when they differ from the engine defaults (Euler, audio
    /// shift 3): "renoise" and the audio shift a LoRA's metadata asked for,
    /// or "pika-flex".
    var sampler: String? = nil
    /// With "pika-flex": which adapter. Videos made before this was recorded
    /// have only the LoRA list.
    var pikaFlex: PikaFlexRecord? = nil
    var audioSigmaShift: Double? = nil
    /// How many seconds this video's sound runs behind its picture: a
    /// continuation that carried the earlier clip's sound over inherits that
    /// clip's lateness and adds the engine's snapping to the audio grid
    /// (JoinedVideoExporter.soundDelay). Joining moves each clip's sound
    /// earlier by it. latentSoundLateness is the lateness of the sound in the
    /// video's .h3lt, which a joined video takes from its last clip.
    var soundLateness: Double? = nil
    var latentSoundLateness: Double? = nil
    /// A joined video: its clips (paths in the project, oldest first), and
    /// how many a つなげて生成 planned (more than joined if it was stopped).
    var joinedClips: [String]? = nil
    var chainPlannedClips: Int? = nil
    /// A video brought in to be continued (動画ファイルの続きを作る): the
    /// file it came from. Not generated - its settings are the form's then.
    var importedFrom: String? = nil
    /// An enlarged copy (2倍に拡大した動画をつくる): the project video it was
    /// made from and the upscaler (VideoUpscaler). The rest is that video's.
    var upscaledFrom: String? = nil
    var upscaler: String? = nil
    /// Its frame size then, [width, height] (the draft keeps the generated
    /// one), and how many times the original's.
    var upscaledSize: [Int]? = nil
    var upscaleFactor: Double? = nil
    /// Open-H3 再生成's strength (OpenH3Strength).
    var upscaleStrength: String? = nil
    /// SeedVR2 動画's windows (SeedVR2VideoWindow): frames per window, frames
    /// shared with the next, whether they cross-fade.
    var upscaleWindowFrames: Int? = nil
    var upscaleOverlapFrames: Int? = nil
    var upscaleBlend: Bool? = nil
    /// The project image its first frame is (ProjectImageRecord.assetID),
    /// when the video was made from one.
    var sourceImage: String? = nil
    /// 参照を圧縮: what it left out (H3CodecOPSDRun; draft.codecopsd says
    /// it was asked for). Absent when it was off.
    var codecopsdRun: H3CodecOPSDRun? = nil
    /// Made from text conditioning computed elsewhere (the API, GitHub issue
    /// #19): its digest, row count and source - the rows themselves are not
    /// kept. draft.prompt is then empty. Absent otherwise.
    var externalConditioning: ExternalConditioningRecord? = nil
    /// Decoded from latents sent to POST /api/decode (GitHub issue #19
    /// Phase 2): what they were (never the latents). Its draft holds no
    /// settings to put back.
    var decodedLatents: LatentsRecord? = nil
    /// The model that made it (the active one when it started, or for a
    /// decoded video the one whose VAEs decoded it, for an Open-H3 copy the
    /// one that redrew it). Absent in videos made
    /// before this was recorded and in one brought in from a file.
    var model: GenerationModelRecord? = nil
    /// Where the DiT's weights came from, as the job decided it
    /// (WeightSource's raw value: "resident", "ssdBF16", "attentionCache",
    /// "ggufInt8", "comfyInt8"); "mixed" for a joined video whose clips
    /// differ. Read as text, so a name a later version adds does not stop
    /// the record from loading. Absent: not known (made before this was
    /// recorded), or no DiT ran (decoded from latents, brought in).
    var weightSource: String? = nil
    /// A joined video: each clip's weightSource, in the order joined.
    var clipWeightSources: [String]? = nil
}

/// Which registered model a video came from: its name and id in Model
/// Management, the folder's name (never its path), and for an imported
/// model the files its parts came from.
struct GenerationModelRecord: Codable, Equatable {
    struct Part: Codable, Equatable {
        /// ModelImportManifest.Part.role: "dit", "ref2va", "textEncoder".
        var role: String
        /// The file it came from (its name only) and its kind, e.g. "Q8_0".
        var source: String
        var type: String
    }
    var name: String
    var id: String?
    var folder: String
    /// H3ModelFamily: "h3" or "hyperflow".
    var family: String
    /// An imported model: the model its other files came from, and its parts.
    var baseModel: String? = nil
    var parts: [Part]? = nil

    init(name: String, id: String?, path: String, family: H3ModelFamily) {
        self.name = name
        self.id = id
        folder = URL(fileURLWithPath: path).lastPathComponent
        self.family = family.rawValue
        if let manifest = ModelImportManifest.load(modelPath: path) {
            baseModel = manifest.baseModel
            parts = manifest.parts.filter { $0.role != "vision" }.map {
                Part(role: $0.role, source: URL(fileURLWithPath: $0.source).lastPathComponent, type: $0.type)
            }
        }
    }
}

struct OpenProject: Equatable {
    var url: URL
    var name: String
    var createdAt: Date
    /// 無題のプロジェクト: kept in the app's own folder until saved.
    var untitled = false
    /// New each time a project is opened, even the same file again: work
    /// started for one opening (制作設定ガイド) is not applied to a later one.
    var openID = UUID()
}

struct ProjectVideo: Identifiable, Equatable {
    var url: URL
    var record: ProjectVideoRecord?
    var id: String { url.path }

    static func == (a: ProjectVideo, b: ProjectVideo) -> Bool {
        a.url == b.url && a.record?.completedAt == b.record?.completedAt
    }
}

struct BatchProgress: Equatable {
    var index: Int
    var total: Int
    /// The clips of a つなげて生成, rather than separate videos.
    var chained = false
}

/// The whole batch's (or chain's) time while it runs: the current video's
/// live estimate plus the ones still to come.
struct BatchTiming: Equatable {
    var elapsed: Double
    var remaining: Double?
    var finishDate: Date?
    var fraction: Double?
}

let batchCountRange = 1 ... 20

enum ProjectError: LocalizedError {
    case notAProject(String)
    case alreadyOpen(String)
    case alreadyExists(String)
    case invalidName

    var errorDescription: String? {
        switch self {
        case .notAProject(let path):
            return String(localized: "プロジェクトのフォルダではありません（project.jsonがありません）: \(path)")
        case .alreadyOpen(let name):
            return String(localized: "「\(name)」は別のウィンドウで開いています。")
        case .alreadyExists(let path):
            return String(localized: "同じ名前のフォルダがすでにあります: \(path)")
        case .invalidName:
            return String(localized: "プロジェクト名を入力してください。")
        }
    }
}

/// Recently opened projects and the one to reopen at launch, shared by all
/// windows; also which projects are open, so two windows never write the
/// same project.json.
@MainActor
final class ProjectStore: ObservableObject {
    static let shared = ProjectStore()

    private static let recentsKey = "h3c-app.recentProjects"
    private static let lastOpenKey = "h3c-app.lastProjectPath"
    /// Untitled projects 保存して更新・再起動 keeps (UpdateKeep) until each
    /// is opened again.
    private static let keptForUpdateKey = "h3c-app.keptForUpdate"
    private static let maxRecents = 10

    @Published private(set) var recents: [URL]
    /// Open project folders and the window (view model) holding each. Weak,
    /// so a window that went away without closing its project never keeps
    /// the project locked.
    private var openOwners: [String: WeakOwner] = [:]
    /// Only the first window reopens the last project at launch.
    var didReopenAtLaunch = false
    /// A project action chosen in the menu bar while no window was open; the
    /// window opened for it performs it (see ContentView).
    var pendingAction: PendingProjectAction?

    private struct WeakOwner {
        weak var owner: GenerationViewModel?
    }

    private init() {
        recents = (UserDefaults.standard.stringArray(forKey: Self.recentsKey) ?? [])
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    /// ~/Movies/H3cApp
    static var defaultParentDirectory: URL {
        let movies = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory() + "/Movies", isDirectory: true)
        return movies.appendingPathComponent("H3cApp", isDirectory: true)
    }

    var lastOpened: URL? {
        UserDefaults.standard.string(forKey: Self.lastOpenKey).map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    /// Recent projects whose project.json still exists.
    var existingRecents: [URL] {
        recents.filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("project.json").path) }
    }

    func noteOpened(_ url: URL, by owner: GenerationViewModel) {
        openOwners[url.standardizedFileURL.path] = WeakOwner(owner: owner)
        recents.removeAll { $0.standardizedFileURL == url.standardizedFileURL }
        recents.insert(url, at: 0)
        recents = Array(recents.prefix(Self.maxRecents))
        UserDefaults.standard.set(recents.map(\.path), forKey: Self.recentsKey)
        UserDefaults.standard.set(url.path, forKey: Self.lastOpenKey)
        let kept = keptForUpdatePaths
        let path = url.standardizedFileURL.path
        if kept.contains(path) { setKeptForUpdate(kept.filter { $0 != path }) }
    }

    private var keptForUpdatePaths: [String] {
        UserDefaults.standard.stringArray(forKey: Self.keptForUpdateKey) ?? []
    }

    private func setKeptForUpdate(_ paths: [String]) {
        if paths.isEmpty { UserDefaults.standard.removeObject(forKey: Self.keptForUpdateKey) }
        else { UserDefaults.standard.set(paths, forKey: Self.keptForUpdateKey) }
    }

    func isKeptForUpdate(_ url: URL) -> Bool {
        keptForUpdatePaths.contains(url.standardizedFileURL.path)
    }

    /// 保存して更新・再起動 (UpdateKeep): these untitled projects stay when
    /// their windows close and at the next launch; `reopen` opens first.
    func keepForUpdate(_ urls: [URL], reopen: URL?) {
        let paths = urls.map(\.standardizedFileURL.path)
        setKeptForUpdate(Array(Set(keptForUpdatePaths + paths)).sorted())
        if let reopen { UserDefaults.standard.set(reopen.path, forKey: Self.lastOpenKey) }
        pendingKept = paths
    }

    /// The update did not quit the app: projects kept only for it go back
    /// to the usual rule (an earlier update's, not yet reopened, stay).
    func dropKeptForUpdate() {
        let pending = Set(pendingKept)
        pendingKept = []
        setKeptForUpdate(keptForUpdatePaths.filter { !pending.contains($0) })
    }

    private var pendingKept: [String] = []

    func noteClosed(_ url: URL, explicitly: Bool) {
        openOwners[url.standardizedFileURL.path] = nil
        if explicitly { UserDefaults.standard.removeObject(forKey: Self.lastOpenKey) }
    }

    /// The live model that has this project open, if any.
    func owner(of url: URL) -> GenerationViewModel? {
        let path = url.standardizedFileURL.path
        guard let owner = openOwners[path]?.owner,
              owner.project?.url.standardizedFileURL.path == path else {
            openOwners[path] = nil
            return nil
        }
        return owner
    }

    /// Whether a window shows this project. A project opened over the API
    /// while no window shows the primary model doesn't count.
    func isOpen(_ url: URL) -> Bool {
        owner(of: url).map { AppModels.shared.isShown($0) } ?? false
    }

    // MARK: 無題のプロジェクト

    /// Where windows keep their untitled projects until they are saved
    /// under a name: Application Support/H3cApp/UntitledProjects/<folder>.
    /// Not legacyUntitledDirectory: versions up to 0.9 delete, at launch,
    /// every project there that holds no video - an image-only one too.
    static var untitledDirectory: URL {
        URL(fileURLWithPath: h3AppSupportDirectory, isDirectory: true)
            .appendingPathComponent("UntitledProjects", isDirectory: true)
    }

    /// Application Support/H3cApp/Untitled: the untitled projects of
    /// versions up to 0.9, which stay where they are.
    static var legacyUntitledDirectory: URL {
        URL(fileURLWithPath: h3AppSupportDirectory, isDirectory: true)
            .appendingPathComponent("Untitled", isDirectory: true)
    }

    static var untitledDirectories: [URL] { [untitledDirectory, legacyUntitledDirectory] }

    /// Whether `url` is a folder in one of the untitled directories.
    static func isUntitledFolder(_ url: URL) -> Bool {
        let parent = url.standardizedFileURL.deletingLastPathComponent().path
        return untitledDirectories.contains { $0.standardizedFileURL.path == parent }
    }

    /// A fresh folder for a new untitled project (not created yet).
    func newUntitledFolder() -> URL {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let base = "untitled-" + formatter.string(from: Date())
        var url = Self.untitledDirectory.appendingPathComponent(base, isDirectory: true)
        var counter = 2
        while FileManager.default.fileExists(atPath: url.path) {
            url = Self.untitledDirectory.appendingPathComponent("\(base)-\(counter)", isDirectory: true)
            counter += 1
        }
        return url
    }

    /// "無題のプロジェクト", or the lowest number no other untitled project
    /// has: those open in other windows and those kept with their videos in
    /// untitledDirectory, so no two untitled projects share a name.
    func untitledName() -> String {
        var taken = Set(openOwners.values.compactMap { $0.owner?.project }.filter(\.untitled).map(\.name))
        for folder in Self.untitledDirectories {
            for name in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] where !name.hasPrefix(".") {
                // A folder left with no project.json (emptied, swept at launch)
                // is no project.
                if let file = try? ProjectFiles.read(folder.appendingPathComponent(name, isDirectory: true)),
                   file.isUntitled {
                    taken.insert(file.name)
                }
            }
        }
        let first = String(localized: "無題のプロジェクト")
        guard taken.contains(first) else { return first }
        var number = 2
        while taken.contains(String(localized: "無題のプロジェクト \(number)")) { number += 1 }
        return String(localized: "無題のプロジェクト \(number)")
    }

    /// Drops a project folder that no longer exists (a deleted or saved
    /// untitled one) from the recents and from reopening at launch.
    func forget(_ url: URL) {
        let path = url.standardizedFileURL.path
        openOwners[path] = nil
        recents.removeAll { $0.standardizedFileURL.path == path }
        UserDefaults.standard.set(recents.map(\.path), forKey: Self.recentsKey)
        if lastOpened?.standardizedFileURL.path == path {
            UserDefaults.standard.removeObject(forKey: Self.lastOpenKey)
        }
    }

    /// What the menus call a project folder: its folder name, or for an
    /// untitled one its name and when it was made (several can be kept).
    func displayName(for url: URL) -> String {
        guard Self.isUntitledFolder(url), let file = try? ProjectFiles.read(url) else { return url.lastPathComponent }
        let date = file.createdAt.formatted(date: .abbreviated, time: .shortened)
        return String(localized: "\(file.name)（\(date)）")
    }

    /// The project folders すべてのプロジェクト looks in: the recent ones,
    /// those in the default folder (~/Movies/H3cApp) and the untitled ones.
    /// A project kept elsewhere and not opened lately is not found - there
    /// is no register of all projects.
    func galleryProjectFolders() -> [URL] {
        var folders = existingRecents
        for parent in [Self.defaultParentDirectory] + Self.untitledDirectories {
            let names = ((try? FileManager.default.contentsOfDirectory(atPath: parent.path)) ?? []).sorted()
            folders += names.filter { !$0.hasPrefix(".") }.map { parent.appendingPathComponent($0, isDirectory: true) }
        }
        var seen = Set<String>()
        return folders.filter { url in
            seen.insert(url.standardizedFileURL.path).inserted
                && FileManager.default.fileExists(atPath: url.appendingPathComponent(ProjectFiles.projectFileName).path)
        }
    }

    /// At launch: untitled projects left with no video or image in them (the
    /// app quit or crashed before their window closed), except the one to
    /// reopen.
    func sweepEmptyUntitledProjects() {
        for folder in Self.untitledDirectories {
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: folder.path) else { continue }
            for name in names where !name.hasPrefix(".") {
                let url = folder.appendingPathComponent(name, isDirectory: true)
                guard url.standardizedFileURL.path != lastOpened?.standardizedFileURL.path,
                      !isKeptForUpdate(url), !ProjectFiles.containsOutput(url) else { continue }
                try? FileManager.default.removeItem(at: url)
                forget(url)
            }
        }
    }
}

enum PendingProjectAction {
    case new
    case choose
    case open(URL)
}

// MARK: - Files

enum ProjectFiles {
    static let projectFileName = "project.json"
    static let referencesFolder = "references"

    static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }()

    static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }()

    static func read(_ projectURL: URL) throws -> ProjectFile {
        let url = projectURL.appendingPathComponent(projectFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ProjectError.notAProject(projectURL.path)
        }
        return try decoder.decode(ProjectFile.self, from: Data(contentsOf: url))
    }

    static func write(_ file: ProjectFile, to projectURL: URL) throws {
        try encoder.encode(file).write(to: projectURL.appendingPathComponent(projectFileName), options: .atomic)
    }

    /// A folder name from a project name: no path separators or colons.
    static func folderName(for name: String) -> String {
        name.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
    }

    /// Stored form of a path: relative when it is inside the project.
    static func stored(_ path: String, in projectURL: URL) -> String {
        let root = projectURL.standardizedFileURL.path + "/"
        let standardized = URL(fileURLWithPath: path).standardizedFileURL.path
        return standardized.hasPrefix(root) ? String(standardized.dropFirst(root.count)) : path
    }

    static func resolved(_ stored: String, in projectURL: URL) -> String {
        stored.hasPrefix("/") ? stored : projectURL.appendingPathComponent(stored).path
    }

    /// Whether a path is already in the project's references folder.
    static func isImported(_ path: String, in projectURL: URL) -> Bool {
        let folder = projectURL.appendingPathComponent(referencesFolder, isDirectory: true)
            .standardizedFileURL.path + "/"
        return URL(fileURLWithPath: path).standardizedFileURL.path.hasPrefix(folder)
    }

    /// Whether `path` is inside `folder` once every symbolic link in both is
    /// resolved (false when either isn't there).
    static func isInside(_ path: String, folder: URL) -> Bool {
        func real(_ path: String) -> String? {
            guard let resolved = realpath(path, nil) else { return nil }
            defer { free(resolved) }
            return String(cString: resolved)
        }
        guard let file = real(path), let root = real(folder.path) else { return false }
        return file.hasPrefix(root.hasSuffix("/") ? root : root + "/")
    }

    /// Copies a file into the project's references folder (once: an identical
    /// file already there is reused) and returns the copy's path. Only files
    /// already in references/ stay where they are - a generated video used as
    /// a reference is copied too, so deleting the video doesn't break it (on
    /// APFS the copy is a clone). With `inside`, only a file that is in that
    /// folder once every symbolic link is resolved (as isInside, for a path a
    /// file on disk named). The file is opened once, and that descriptor is
    /// what is checked and copied: a link is copied as the file it leads to,
    /// and swapping the path afterwards changes nothing. Reads and copies
    /// files: call it off the main actor.
    static func importReference(_ path: String, into projectURL: URL, inside container: URL? = nil) throws -> String {
        if isImported(path, in: projectURL) { return path }
        func posixError() -> POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        // Without waiting for a pipe's writer; a regular file reads the same.
        let fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw posixError() }
        defer { close(fd) }
        // A file: not a folder, whose whole contents would be copied, nor a
        // device or a pipe.
        var info = stat()
        guard fstat(fd, &info) == 0 else { throw posixError() }
        guard info.st_mode & S_IFMT == S_IFREG else { throw POSIXError(.EFTYPE) }
        _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK)
        if let container {
            // Where the opened file really is, not what the path says now.
            var real = [CChar](repeating: 0, count: Int(MAXPATHLEN))
            guard fcntl(fd, F_GETPATH, &real) == 0 else { throw posixError() }
            guard let root = realpath(container.path, nil) else { throw posixError() }
            defer { free(root) }
            let folder = String(cString: root)
            guard String(cString: real).hasPrefix(folder.hasSuffix("/") ? folder : folder + "/") else {
                throw POSIXError(.EPERM)
            }
        }
        let folder = projectURL.appendingPathComponent(referencesFolder, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        // The project's own folder, not a link to another place (a project
        // folder can come from anyone): the copy is written into it. Opened
        // once, and every name below is looked up in that opened folder, so
        // making it a link afterwards sends nothing elsewhere.
        let directory = open(folder.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard directory >= 0 else { throw POSIXError(.ENOTDIR) }
        defer { close(directory) }
        let source = URL(fileURLWithPath: path)
        let stem = source.deletingPathExtension().lastPathComponent
        let ext = source.pathExtension
        var name = source.lastPathComponent
        var counter = 2
        // The copy already there under `name` or a later one, if any; else
        // `name` is left at the first free one.
        func copyAlreadyThere() -> String? {
            var existing = stat()
            while fstatat(directory, name, &existing, AT_SYMLINK_NOFOLLOW) == 0 {
                if holdsSameBytes(fd, size: info.st_size, asFile: name, in: directory) {
                    return folder.appendingPathComponent(name).path
                }
                name = ext.isEmpty ? "\(stem) \(counter)" : "\(stem) \(counter).\(ext)"
                counter += 1
            }
            return nil
        }
        if let copy = copyAlreadyThere() { return copy }
        // The copy would keep the source's mode, but the project folder may
        // be one others can read while the source wasn't: make it owner-only
        // in a private folder (on the same volume, so still a clone) before
        // it appears in references/.
        let staging = try (try? FileManager.default.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                                         appropriateFor: folder, create: true))
            ?? FileManager.default.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                       appropriateFor: FileManager.default.temporaryDirectory, create: true)
        defer { try? FileManager.default.removeItem(at: staging) }
        let staged = staging.appendingPathComponent(source.lastPathComponent)
        let mode = info.st_mode & 0o700
        // A clone of the opened file where the volume can make one, else
        // its bytes.
        if fclonefileat(fd, AT_FDCWD, staged.path, 0) == 0 {
            guard chmod(staged.path, mode) == 0 else { throw posixError() }
        } else {
            let out = open(staged.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode)
            guard out >= 0 else { throw posixError() }
            defer { close(out) }
            guard fcopyfile(fd, out, nil, copyfile_flags_t(COPYFILE_DATA)) == 0, fchmod(out, mode) == 0 else {
                throw posixError()
            }
        }
        // Into the opened folder, never over a file that appeared meanwhile.
        // One that did is most often another copy of the same file made at
        // the same moment (two requests naming one upload): the same bytes
        // are that copy; other bytes send this one on to the next free name.
        for _ in 0..<64 {
            if renameatx_np(AT_FDCWD, staged.path, directory, name, UInt32(RENAME_EXCL)) == 0 {
                return folder.appendingPathComponent(name).path
            }
            if errno == EEXIST {
                if let copy = copyAlreadyThere() { return copy }
                continue
            }
            // The private folder was on another volume: the bytes, then.
            guard errno == EXDEV else { throw posixError() }
            let out = openat(directory, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode)
            if out < 0 {
                guard errno == EEXIST else { throw posixError() }
                if let copy = copyAlreadyThere() { return copy }
                continue
            }
            defer { close(out) }
            guard lseek(fd, 0, SEEK_SET) == 0,
                  fcopyfile(fd, out, nil, copyfile_flags_t(COPYFILE_DATA)) == 0, fchmod(out, mode) == 0 else {
                let failure = posixError()
                unlinkat(directory, name, 0)
                throw failure
            }
            return folder.appendingPathComponent(name).path
        }
        throw POSIXError(.EEXIST) // (names kept being taken: give up rather than go on)
    }

    /// Whether the regular file `name` in the open folder `directory` (not a
    /// link to one) holds the same bytes as the open file `fd`, whose read
    /// position is left alone.
    private static func holdsSameBytes(_ fd: Int32, size: off_t, asFile name: String, in directory: Int32) -> Bool {
        let other = openat(directory, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard other >= 0 else { return false }
        defer { close(other) }
        var info = stat()
        guard fstat(other, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == size else { return false }
        let count = 1 << 20
        var mine = [UInt8](repeating: 0, count: count), theirs = mine
        var offset: off_t = 0
        while offset < size {
            let read = pread(fd, &mine, count, offset)
            guard read > 0, pread(other, &theirs, read, offset) == read, memcmp(mine, theirs, read) == 0 else {
                return false
            }
            offset += off_t(read)
        }
        return true
    }

    /// "20261004-153012_seed123", unique within the folder.
    /// The name label a saved video's record gives: "decoded" for one
    /// decoded from latents, else "seed<n>".
    static func videoLabel(_ record: ProjectVideoRecord) -> String {
        record.isDecodedFromLatents ? decodedVideoLabel : "seed\(UInt64(record.seed) ?? 0)"
    }

    static let decodedVideoLabel = "decoded"

    static func videoBaseName(completedAt: Date, seed: UInt64, in folder: URL) -> String {
        videoBaseName(completedAt: completedAt, label: "seed\(seed)", in: folder)
    }

    /// "20261225-173046_<label>", with -2, -3... when the folder has it
    /// already: the label is "seed<n>", or "decoded" for a video decoded
    /// from latents, which has no seed.
    static func videoBaseName(completedAt: Date, label: String, in folder: URL) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let base = "\(formatter.string(from: completedAt))_\(label)"
        var name = base
        var counter = 2
        while FileManager.default.fileExists(atPath: folder.appendingPathComponent(name + ".mp4").path) {
            name = "\(base)-\(counter)"
            counter += 1
        }
        return name
    }

    /// Whether a video made in the project is in the folder or below it (a
    /// つなげて生成's clips) - not a video copied in as a reference.
    static func containsVideo(_ folder: URL) -> Bool {
        guard let walker = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil) else {
            return false
        }
        for case let url as URL in walker {
            if url.lastPathComponent == referencesFolder && url.deletingLastPathComponent().standardizedFileURL.path
                == folder.standardizedFileURL.path {
                walker.skipDescendants()
            } else if url.pathExtension.lowercased() == "mp4" {
                return true
            }
        }
        return false
    }

    static func videos(in projectURL: URL) -> [ProjectVideo] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: projectURL.path)) ?? []
        // Not hidden files: an enlargement being written (VideoUpscale).
        let videos = names.filter { !$0.hasPrefix(".") && $0.lowercased().hasSuffix(".mp4") }.map { name -> ProjectVideo in
            let url = projectURL.appendingPathComponent(name)
            let recordURL = url.deletingPathExtension().appendingPathExtension("json")
            let record = (try? Data(contentsOf: recordURL)).flatMap { try? decoder.decode(ProjectVideoRecord.self, from: $0) }
            return ProjectVideo(url: url, record: record)
        }
        // Newest first; the file names sort by completion time too.
        return videos.sorted { $0.url.lastPathComponent > $1.url.lastPathComponent }
    }
}

extension H3ReferenceKind {
    var storedName: String {
        switch self {
        case .image: return "image"
        case .video: return "video"
        case .audio: return "audio"
        case .videoAudio: return "videoAudio"
        case .refmod: return "refmod"
        }
    }

    init?(storedName: String) {
        switch storedName {
        case "image": self = .image
        case "video": self = .video
        case "audio": self = .audio
        case "videoAudio": self = .videoAudio
        case "refmod": self = .refmod
        default: return nil
        }
    }
}

// MARK: - The window's project

extension GenerationViewModel {
    /// The form as a draft. Paths stay absolute here; ProjectFiles.stored
    /// makes them relative when written.
    func currentDraft() -> ProjectDraft {
        ProjectDraft(
            prompt: prompt,
            creationMethod: creationMethod.rawValue,
            imageInputMode: imageInputMode.rawValue,
            firstFrame: firstFramePath,
            lastFrame: lastFramePath,
            references: referenceImages.map { ProjectDraft.Reference($0) },
            sizeProfile: sizeProfile.rawValue,
            seconds: seconds,
            steps: steps,
            denoiseReuse: denoiseReuse,
            computeMode: computeMode.rawValue,
            speedMode: speedMode.rawValue,
            fastAttention: fastAttention,
            ditLayers: ditLayers,
            seedFixed: seedFixed,
            seed: seedText,
            // The form's stack, even while a HyperFlow model ignores it
            // (makeRequest records what actually ran).
            loras: library.enabledLoRAs.map { .init(path: $0.path, strength: $0.strength) },
            forcedAudio: forcedAudioPath,
            forcedAudioOffset: forcedAudioPath == nil ? nil : forcedAudioOffset,
            continueFrom: continuation?.videoURL.path,
            continueFrames: continuation?.frames,
            chained: isChained ? true : nil,
            chainClipFrames: chainClipLength == defaultChainClipLength ? nil : chainClipLength.frames,
            clipPrompts: storedClipPrompts,
            clipReferences: storedClipReferences,
            chainCustom: chainCustom ? true : nil,
            customClips: customClips.isEmpty ? nil : customClips,
            solTau: solAttention ? solStrength.tau : nil,
            textEncoder: textEncoder == .standard ? nil : textEncoder.rawValue,
            ditLayerOrder: ditLayerOrder.storedValue,
            codecopsd: compressReferences ? true : nil,
            codecopsdPika: compressPikaReferences ? true : nil,
            codecopsdCorrection: correctReferences ? true : nil)
    }

    /// Puts a draft into the form. Relative paths resolve against
    /// `projectURL`. Returns the LoRA files that aren't registered (they
    /// can't be switched on).
    @discardableResult
    func applyDraft(_ draft: ProjectDraft, projectURL: URL?) -> [String] {
        func resolve(_ path: String) -> String {
            projectURL.map { ProjectFiles.resolved(path, in: $0) } ?? path
        }
        prompt = draft.prompt
        if let method = CreationMethod(rawValue: draft.creationMethod) { creationMethod = method }
        if let mode = ImageInputMode(rawValue: draft.imageInputMode) { imageInputMode = mode }
        firstFramePath = draft.firstFrame.map(resolve)
        lastFramePath = draft.lastFrame.map(resolve)
        forcedAudioPath = draft.forcedAudio.map(resolve)
        forcedAudioOffset = draft.forcedAudioOffset ?? 0
        continuation = draft.continueFrom.map { URL(fileURLWithPath: resolve($0)) }.flatMap { url in
            let video = ProjectVideo(url: url, record: ProjectFiles.record(for: url))
            guard let latent = continuationLatent(of: video) else { return nil }
            // A length the engine can't carry over (project.json can be
            // edited by hand) counts as absent.
            let frames = draft.continueFrames.flatMap { continuationFrameCounts.contains($0) ? $0 : nil }
            return ContinuationSource(videoURL: url, latentURL: latent, sizeProfileRaw: draft.sizeProfile,
                                      frames: frames ?? continuationFrames,
                                      enlargement: enlargement(of: video))
        }
        referenceImages = draft.references.compactMap { $0.input(resolve: resolve) }
        if let profile = SizeProfile(rawValue: draft.sizeProfile) { sizeProfile = profile }
        chained = draft.chained ?? false
        chainClipLength = draft.chainClipFrames.flatMap(ChainClipLength.init(rawValue:)) ?? defaultChainClipLength
        clipPrompts = draft.clipPrompts ?? []
        clipReferences = draft.clipReferences ?? []
        chainCustom = draft.chainCustom ?? false
        customClips = (draft.customClips ?? []).map { $0.mappingPaths(resolve) }
        seconds = draft.seconds.clamped(to: currentSecondsRange)
        if let speed = SpeedMode(rawValue: draft.speedMode) { speedMode = speed }
        denoiseReuse = draft.denoiseReuse.clamped(to: reuseRange)
        ditLayers = draft.ditLayers.clamped(to: ditLayersRange)
        ditLayerOrder = DitLayerOrder(stored: draft.ditLayerOrder)
        if let mode = ComputeMode(rawValue: draft.computeMode), mode != .attentionCache || supportsInt8Cache {
            computeMode = mode
        }
        fastAttention = draft.fastAttention && fastAttentionAvailable
        solAttention = draft.solTau != nil && fastAttentionAvailable
        if let tau = draft.solTau { solStrength = SolStrength(tau: tau) }
        textEncoder = draft.textEncoder.flatMap(TextEncoderChoice.init(rawValue:)) ?? .standard
        compressReferences = draft.codecopsd ?? false
        compressPikaReferences = draft.codecopsdPika ?? false
        correctReferences = draft.codecopsdCorrection ?? false
        seedText = draft.seed
        seedFixed = draft.seedFixed
        let missing = draft.loras.filter { library.loraEntry(forPath: $0.path) == nil }.map(\.path)
        applyLoRAs(draft.loras.map { ($0.path, $0.strength) })
        // After the LoRAs: a Turbo LoRA moves steps to its own count, and
        // the draft's value should win. A HyperFlow model only takes 4/6/8;
        // a HyperFlow draft's few steps would ruin a plain H3 run, so the
        // current count stays then.
        if let choices = fixedSteps {
            steps = choices.contains(draft.steps) ? draft.steps : modelFamily.defaultSteps
        } else if (draft.modelFamily.flatMap(H3ModelFamily.init(rawValue:)) ?? .h3).stepChoices.isEmpty {
            steps = draft.steps.clamped(to: stepsRange)
        }
        activePresetID = nil
        return missing
    }

    /// The form's input files: the ones copied into its project.
    var formInputPaths: [String] {
        [firstFramePath, lastFramePath, forcedAudioPath].compactMap { $0 } + referenceImages.map(\.path)
            + customClips.flatMap(\.paths) + imageEditReferences
    }

    /// A file on disk (project.json, a video's record, a storyboard) named
    /// these input paths for `folder` (fileNamedInputs). Those in `keeping`
    /// (what the form already held, which is copied into the open project
    /// anyway) stay as they were.
    func noteInputsNamedOnDisk(_ paths: [String], for folder: URL, keeping: [String] = []) {
        let kept = Set(keeping)
        for path in paths where !kept.contains(path) { fileNamedInputs[path] = folder }
    }

    /// The user picked these files: they are copied in like any other.
    func noteInputsChosen(_ paths: [String]) {
        for path in paths { fileNamedInputs[path] = nil }
    }

    // MARK: Open / create / close

    func createProject(name: String, parent: URL) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { projectMessage = ProjectError.invalidName.localizedDescription; return }
        let url = parent.appendingPathComponent(ProjectFiles.folderName(for: trimmed), isDirectory: true)
        do {
            if FileManager.default.fileExists(atPath: url.path) { throw ProjectError.alreadyExists(url.path) }
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            let now = Date()
            let file = ProjectFile(name: trimmed, createdAt: now, updatedAt: now, batchCount: 1,
                                   draft: currentDraft(), generationKind: storedGenerationKind,
                                   imageDraft: currentImageDraft())
            try ProjectFiles.write(file, to: url)
            // The current form becomes the project's; its references are
            // copied in on the first save below.
            try attachProject(url: url, file: file, applyingDraft: false)
            saveProjectIfChanged(force: true)
        } catch {
            projectMessage = error.localizedDescription
        }
    }

    func openProject(at url: URL) {
        do {
            let file = try ProjectFiles.read(url)
            try attachProject(url: url, file: file, applyingDraft: true)
        } catch {
            projectMessage = error.localizedDescription
        }
    }

    // MARK: Several videos without a project

    /// The composer's generate action. Several videos are kept in a
    /// project, so with none open it asks for one first (BatchProjectSheet),
    /// which generates once the project is set - or not at all if cancelled.
    func requestGenerate() {
        guard canGenerate else { return }
        if generationKind == .image {
            generateImages()
            return
        }
        if project == nil && (batchCount > 1 || isChained) {
            projectMessage = nil
            showingBatchProject = true
        } else {
            generate()
        }
    }

    /// BatchProjectSheet: a new project from the current form, then the batch.
    func createProjectAndGenerate(name: String, parent: URL) -> Bool {
        let count = batchCount
        createProject(name: name, parent: parent)
        return generateBatchInAttachedProject(count: count)
    }

    /// Whether an existing project's saved prompt and settings differ from
    /// the form's, so choosing it would overwrite them. Input files compare
    /// by name: one from outside the project is copied in under its name.
    func projectDraftDiffers(at url: URL) -> Bool {
        guard let file = try? ProjectFiles.read(url) else { return false }
        func byName(_ draft: ProjectDraft) -> ProjectDraft {
            var draft = draft
            let name = { (path: String) in URL(fileURLWithPath: path).lastPathComponent }
            draft.firstFrame = draft.firstFrame.map(name)
            draft.lastFrame = draft.lastFrame.map(name)
            draft.forcedAudio = draft.forcedAudio.map(name)
            draft.continueFrom = draft.continueFrom.map(name)
            draft.references = draft.references.map { .init(kind: $0.kind, path: name($0.path)) }
            return draft
        }
        return byName(currentDraft()) != byName(file.draft)
    }

    /// BatchProjectSheet: an existing project, keeping the current form (it
    /// replaces the project's saved one, as a new project takes the form)
    /// rather than loading the project's, then the batch.
    func openProjectAndGenerate(at url: URL) -> Bool {
        let count = batchCount
        do {
            let file = try ProjectFiles.read(url)
            try attachProject(url: url, file: file, applyingDraft: false)
        } catch {
            projectMessage = error.localizedDescription
            return false
        }
        return generateBatchInAttachedProject(count: count)
    }

    private func generateBatchInAttachedProject(count: Int) -> Bool {
        guard project != nil else { return false }
        // Attaching loads the project's own count; the one chosen stays.
        batchCount = count
        saveProjectIfChanged(force: true)
        generate()
        return true
    }

    // MARK: Save as project

    /// The temp video in the preview with its record, if saving as a project
    /// can take it along.
    var savableTemporaryResult: (url: URL, record: ProjectVideoRecord)? {
        guard !isGenerating, let resultURL, isTemporaryResult(resultURL),
              let record = temporaryResultRecord, record.video == resultURL.lastPathComponent,
              FileManager.default.fileExists(atPath: resultURL.path) else { return nil }
        return (resultURL, record)
    }

    /// プロジェクトとして保存: a new project from the current form (as
    /// 新規プロジェクト), also moving in the temp video shown in the preview
    /// with its record.
    func saveAsProject(name: String, parent: URL) {
        let pending = savableTemporaryResult
        createProject(name: name, parent: parent)
        guard let project, let pending else { return }
        guard let stored = storeInProject(videoAt: pending.url, projectURL: project.url,
                                          record: pending.record,
                                          completedAt: pending.record.completedAt,
                                          label: ProjectFiles.videoLabel(pending.record)) else { return }
        temporaryResultRecord = nil
        resultURL = stored
        importRecordReferences(
            at: stored.deletingPathExtension().appendingPathExtension("json"), projectURL: project.url)
        if continueAfterSavingAsProject {
            continueAfterSavingAsProject = false
            reloadProjectVideos()
            if let video = projectVideos.first(where: { $0.url == stored }) { continueFromProjectVideo(video) }
        }
    }

    /// A record made outside a project points at its input files where they
    /// were: copy them into the project (an identical file already there is
    /// reused) off the main actor, and point the record at the copies.
    private func importRecordReferences(at recordURL: URL, projectURL: URL) {
        // As for the form's (referencesToImport): a path a file on disk named
        // only from inside the folder it was named for.
        let named = fileNamedInputs
        Task { [weak self] in
            let changed = await Task.detached(priority: .utility) { () -> Bool in
                guard let data = try? Data(contentsOf: recordURL),
                      var record = try? ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: data)
                else { return false }
                func imported(_ path: String) -> String {
                    guard path.hasPrefix("/"), FileManager.default.fileExists(atPath: path),
                          named[path].map({ ProjectFiles.isInside(path, folder: $0) }) ?? true,
                          let copy = try? ProjectFiles.importReference(path, into: projectURL, inside: named[path])
                    else { return path }
                    ProjectFiles.importImageSidecars(of: path, toCopy: copy)
                    return ProjectFiles.stored(copy, in: projectURL)
                }
                let before = record.draft
                record.draft.firstFrame = record.draft.firstFrame.map(imported)
                record.draft.lastFrame = record.draft.lastFrame.map(imported)
                record.draft.references = record.draft.references.map {
                    .init(kind: $0.kind, path: imported($0.path))
                }
                guard record.draft != before,
                      let encoded = try? ProjectFiles.encoder.encode(record) else { return false }
                return (try? encoded.write(to: recordURL, options: .atomic)) != nil
            }.value
            guard let self, changed, self.project?.url == projectURL else { return }
            self.reloadProjectVideos()
        }
    }

    func chooseAndOpenProject() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = ProjectStore.defaultParentDirectory
        if panel.runModal() == .OK, let url = panel.url { openProject(at: url) }
    }

    /// At launch, the first window reopens the project that was open when
    /// the app quit. Returns whether it did.
    func reopenLastProjectIfAny() -> Bool {
        let store = ProjectStore.shared
        guard !store.didReopenAtLaunch else { return false }
        store.didReopenAtLaunch = true
        guard let url = store.lastOpened,
              FileManager.default.fileExists(atPath: url.appendingPathComponent(ProjectFiles.projectFileName).path)
        else { return false }
        openProject(at: url)
        return project != nil
    }

    /// `draftOnDisk`: `file` was read from the folder's project.json (rather
    /// than being the form this window just saved), which anyone could have
    /// written.
    private func attachProject(url: URL, file: ProjectFile, applyingDraft: Bool, draftOnDisk: Bool = true) throws {
        if project?.url.standardizedFileURL == url.standardizedFileURL { return }
        if let owner = ProjectStore.shared.owner(of: url), owner !== self {
            guard !AppModels.shared.isShown(owner) else { throw ProjectError.alreadyOpen(file.name) }
            // Opened over the API with no window showing the primary
            // model: hand it over.
            owner.closeProject(explicitly: false)
        }
        closeProject(explicitly: false)
        if applyingDraft {
            if draftOnDisk {
                noteInputsNamedOnDisk(file.draft.inputPaths(in: url), for: url)
                noteInputsNamedOnDisk((file.imageDraft?.references ?? []).map { ProjectFiles.resolved($0, in: url) },
                                      for: url)
            }
            let missing = applyDraft(file.draft, projectURL: url)
            if !missing.isEmpty {
                let names = missing.map { URL(fileURLWithPath: $0).lastPathComponent }.joined(separator: ", ")
                projectMessage = String(localized: "登録されていない追加モデル（LoRA）は使えません: \(names)")
            }
        }
        batchCount = file.batchCount.clamped(to: batchCountRange)
        if applyingDraft {
            // A project from before images opens as it was: making videos.
            generationKind = file.generationKind.flatMap(GenerationKind.init(rawValue:)) ?? .video
            // Its own image side, or a blank one: not the last project's.
            applyImageDraft(file.imageDraft ?? .blank, projectURL: url)
        }
        project = OpenProject(url: url, name: file.name, createdAt: file.createdAt,
                              untitled: file.isUntitled)
        lastSavedProjectFile = file
        untitledBaseline = file.isUntitled ? (file.draft, file.imageDraft) : nil
        // Kept by an update for what was typed in it: still worth keeping.
        untitledHeldInput = file.isUntitled && ProjectStore.shared.isKeptForUpdate(url)
        ProjectStore.shared.noteOpened(url, by: self)
        reloadProjectVideos()
        startProjectAutosave()
    }

    /// Saves the form first. `explicitly` (the user closed it, rather than
    /// opening another) also stops it reopening at the next launch.
    func closeProject(explicitly: Bool = true) {
        guard let project else { return }
        saveProjectIfChanged()
        projectAutosave = nil
        ProjectStore.shared.noteClosed(project.url, explicitly: explicitly)
        // A video of the closed project leaves the preview with it, so the
        // next window (or the form without a project) starts empty. A temp
        // result from before the project, or one still being made, stays.
        let folder = project.url.standardizedFileURL.path + "/"
        if !isGenerating, let resultURL,
           resultURL.standardizedFileURL.path.hasPrefix(folder) {
            self.resultURL = nil
            lastResult = nil
        }
        if let displayedImage, displayedImage.url.standardizedFileURL.path.hasPrefix(folder) {
            self.displayedImage = nil
        }
        // An untitled project with no video or image made in it has nothing
        // to keep: it goes. One with any stays, listed under 最近のプロジェクト.
        if project.untitled, !isGenerating, !isUpscalingVideo, !isImportingVideo, !isExportingJoined,
           !isImportingImages, !ProjectFiles.containsOutput(project.url),
           !ProjectStore.shared.isKeptForUpdate(project.url) {
            ProjectStore.shared.forget(project.url)
            let references = project.url.appendingPathComponent(ProjectFiles.referencesFolder, isDirectory: true)
            if ((try? FileManager.default.contentsOfDirectory(atPath: references.path)) ?? []).isEmpty {
                try? FileManager.default.removeItem(at: project.url)
            } else {
                // The form can still point at the copies of its input files
                // in it, which the next project copies in on its first save:
                // only the project goes now, the folder at the next launch
                // (ProjectStore.sweepEmptyUntitledProjects).
                try? FileManager.default.removeItem(
                    at: project.url.appendingPathComponent(ProjectFiles.projectFileName))
            }
        }
        self.project = nil
        untitledBaseline = nil
        untitledHeldInput = false
        projectVideos = []
        projectImages = []
        lastSavedProjectFile = nil
    }

    // MARK: 無題のプロジェクト

    /// A window with no project of its own gets a 無題のプロジェクト: a
    /// project folder in the app's own folder (ProjectStore.untitledDirectory)
    /// holding the form and every video made in the window, with records and
    /// latents like any project's, until it is saved under a name.
    func startUntitledProject() {
        guard project == nil else { return }
        let store = ProjectStore.shared
        let url = store.newUntitledFolder()
        do {
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            let now = Date()
            let file = ProjectFile(name: store.untitledName(), createdAt: now, updatedAt: now,
                                   batchCount: batchCount, draft: currentDraft(), untitledProject: true,
                                   generationKind: storedGenerationKind, imageDraft: currentImageDraft())
            try ProjectFiles.write(file, to: url)
            try attachProject(url: url, file: file, applyingDraft: false)
            saveProjectIfChanged(force: true)
            // As stored (paths relative to the folder), so only what the
            // user changes counts.
            untitledBaseline = lastSavedProjectFile.map { ($0.draft, $0.imageDraft) }
        } catch {
            try? FileManager.default.removeItem(at: url)
            projectMessage = String(localized: "無題のプロジェクトを作れませんでした（詳細: \(error.localizedDescription)）")
        }
    }

    /// プロジェクトを閉じる from a window: it goes on with a new untitled
    /// project, as a new window does.
    func closeProjectToUntitled() {
        closeProject()
        if AppModels.shared.isShown(self) { startUntitledProject() }
    }

    /// Whether closing would only swap an empty untitled project for another.
    var closingProjectChangesNothing: Bool {
        guard let project, project.untitled else { return false }
        return projectVideos.isEmpty && projectImages.isEmpty
    }

    /// Why the project's files can't be moved now (nil when they can): a
    /// generation, an enlargement, an import or an export writing them.
    var projectFilesBusyReason: String? {
        guard isGenerating || isUpscalingVideo || isImportingVideo || isExportingJoined
                || isImportingImages || isMovingProjectFiles || referenceImportTask != nil
                || copyingUploads > 0 else { return nil }
        return String(localized: "生成・拡大・取り込み・書き出し・ファイルの移動が終わってから、もう一度お試しください。")
    }

    /// プロジェクトとして保存 for a 無題のプロジェクト: its folder, with every
    /// video made so far, moves to `parent`/`name` and the project takes
    /// that name. Returns whether it did; projectMessage says why not.
    func saveUntitledProject(name: String, parent: URL) async -> Bool {
        guard let project, project.untitled, lastSavedProjectFile != nil else { return false }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            projectMessage = ProjectError.invalidName.localizedDescription
            return false
        }
        if let busy = projectFilesBusyReason {
            projectMessage = busy
            return false
        }
        let destination = parent.appendingPathComponent(ProjectFiles.folderName(for: trimmed), isDirectory: true)
        guard !FileManager.default.fileExists(atPath: destination.path) else {
            projectMessage = ProjectError.alreadyExists(destination.path).localizedDescription
            return false
        }
        // The form as it is, with paths relative to the folder, so they hold
        // wherever it goes.
        saveProjectIfChanged(force: true, importingReferences: false)
        guard var file = lastSavedProjectFile else { return false }
        file.name = trimmed
        file.untitled = nil
        file.untitledProject = nil
        file.updatedAt = Date()
        let saved = file
        let source = project.url
        let shown = resultURL.map { ProjectFiles.stored($0.path, in: source) }
        // Input paths a file on disk named, as they will be once the form is
        // the saved draft again in the moved folder (worked out now, while
        // the files are where the paths say).
        var namedAfterMove: [String: URL] = [:]
        for (path, folder) in fileNamedInputs {
            let moved = ProjectFiles.resolved(ProjectFiles.stored(path, in: source), in: destination)
            namedAfterMove[moved] = folder.standardizedFileURL == source.standardizedFileURL ? destination : folder
        }
        // Nothing writes into the folder while it moves (it can take a
        // while to another volume).
        projectAutosave = nil
        isMovingProjectFiles = true
        defer { isMovingProjectFiles = false }
        let failure: Error? = await Task.detached(priority: .userInitiated) {
            do {
                try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
                try FileManager.default.moveItem(at: source, to: destination)
            } catch {
                return error
            }
            // Moved: a failure from here on still leaves the project there.
            try? ProjectFiles.write(saved, to: destination)
            return nil
        }.value
        if let failure {
            startProjectAutosave()
            projectMessage = String(localized: "プロジェクトを保存できませんでした（詳細: \(failure.localizedDescription)）")
            return false
        }
        ProjectStore.shared.noteClosed(source, explicitly: false)
        ProjectStore.shared.forget(source)
        self.project = nil
        lastSavedProjectFile = nil
        fileNamedInputs.merge(namedAfterMove) { _, moved in moved }
        do {
            // The form again from the saved draft, so its files are the
            // moved ones. The form's own: what was picked stays picked.
            try attachProject(url: destination, file: saved, applyingDraft: true, draftOnDisk: false)
        } catch {
            projectMessage = error.localizedDescription
            return false
        }
        if let shown, !shown.hasPrefix("/") { resultURL = destination.appendingPathComponent(shown) }
        return true
    }

    // MARK: Moving a video to another project

    /// 別のプロジェクトに移動: the video, its record and latent (and a
    /// つなげて生成's clips) go to the project at `destination`, the record's
    /// input files copied into that project's references. Returns nil when
    /// done, else why not.
    func moveProjectVideo(_ video: ProjectVideo, to destination: URL) async -> String? {
        guard let project else { return String(localized: "プロジェクトが開いていません。") }
        if let busy = projectFilesBusyReason { return busy }
        let target = destination.standardizedFileURL
        guard target.path != project.url.standardizedFileURL.path else {
            return String(localized: "移動先が今のプロジェクトです。ほかのプロジェクトを選んでください。")
        }
        guard (try? ProjectFiles.read(target)) != nil else {
            return ProjectError.notAProject(target.path).localizedDescription
        }
        guard FileManager.default.fileExists(atPath: video.url.path) else {
            return String(localized: "動画が見つかりません: \(video.url.lastPathComponent)")
        }
        // Enlarged copies made before the latent was copied along use this
        // video's: they get their own copy before it leaves.
        let name = video.url.lastPathComponent
        let copies = projectVideos.filter {
            $0.record?.upscaledFrom == name
                && !FileManager.default.fileExists(atPath: ProjectFiles.latentURL(for: $0.url).path)
        }.map(\.url)
        let move = ProjectFiles.VideoMove(video: video.url, sourceProject: project.url,
                                          destinationProject: target, chainFolder: chainFolder(of: video),
                                          latent: continuationLatent(of: video), enlargedCopies: copies)
        isMovingProjectFiles = true
        defer { isMovingProjectFiles = false }
        let result = await Task.detached(priority: .userInitiated) { Result { try ProjectFiles.moveVideo(move) } }.value
        switch result {
        case .failure(let error):
            reloadProjectVideos()
            return String(localized: "動画を移動できませんでした（詳細: \(error.localizedDescription)）")
        case .success(let moved):
            if resultURL == video.url { resultURL = nil; lastResult = nil }
            if continuation?.videoURL == video.url { continuation = nil }
            reloadProjectVideos()
            ProjectStore.shared.owner(of: target)?.reloadProjectVideos()
            let projectName = (try? ProjectFiles.read(target).name) ?? target.lastPathComponent
            projectMessage = String(localized: "\(name)を「\(projectName)」に移動しました（\(moved.lastPathComponent)）")
            projectMessageFile = moved
            return nil
        }
    }

    func reloadProjectVideos() {
        projectVideos = project.map { ProjectFiles.videos(in: $0.url) } ?? []
        reloadProjectImages()
    }

    // MARK: Saving

    private func startProjectAutosave() {
        projectAutosave = objectWillChange.merge(with: library.objectWillChange)
            .debounce(for: .seconds(1), scheduler: RunLoop.main)
            .sink { [weak self] in
                MainActor.assumeIsolated { self?.saveProjectIfChanged() }
            }
    }

    /// Writes project.json when something changed. References from outside
    /// the project are copied into it in the background (startReferenceImport),
    /// which saves again with the copies once done.
    /// False only when writing failed (作業中の保護 checks it before an update).
    @discardableResult
    func saveProjectIfChanged(force: Bool = false, importingReferences: Bool = true) -> Bool {
        guard let project, var file = lastSavedProjectFile else { return true }
        if importingReferences { startReferenceImport() }
        var draft = currentDraft()
        draft.firstFrame = draft.firstFrame.map { ProjectFiles.stored($0, in: project.url) }
        draft.lastFrame = draft.lastFrame.map { ProjectFiles.stored($0, in: project.url) }
        draft.forcedAudio = draft.forcedAudio.map { ProjectFiles.stored($0, in: project.url) }
        draft.continueFrom = draft.continueFrom.map { ProjectFiles.stored($0, in: project.url) }
        draft.references = draft.references.map { $0.mappingPath { ProjectFiles.stored($0, in: project.url) } }
        draft = draft.mappingClipPaths { ProjectFiles.stored($0, in: project.url) }
        let imageDraft = currentImageDraft()
        guard force || draft != file.draft || batchCount != file.batchCount
                || storedGenerationKind != file.generationKind || imageDraft != file.imageDraft else { return true }
        file.draft = draft
        file.batchCount = batchCount
        file.generationKind = storedGenerationKind
        file.imageDraft = imageDraft
        file.updatedAt = Date()
        do {
            try ProjectFiles.write(file, to: project.url)
            lastSavedProjectFile = file
            return true
        } catch {
            projectMessage = String(localized: "プロジェクトを保存できませんでした（詳細: \(error.localizedDescription)）")
            return false
        }
    }

    /// The form's input files that still have to be copied into the project.
    /// One a file on disk named (rather than the user picking it) only from
    /// inside the folder it was named for: project.json or a record can name
    /// any file the user can read.
    private func referencesToImport(for projectURL: URL) -> [String] {
        let paths = formInputPaths.filter { path in
            !ProjectFiles.isImported(path, in: projectURL) && FileManager.default.fileExists(atPath: path)
                && !failedReferenceImports.contains(projectURL.path + "\n" + path)
                && fileNamedInputs[path].map { ProjectFiles.isInside(path, folder: $0) } ?? true
        }
        return Array(Set(paths))
    }

    /// Copies outside references into the project off the main actor (large
    /// videos would otherwise stall every window), then points the form at
    /// the copies and saves. One copy job at a time; generate() waits for it.
    func startReferenceImport() {
        guard referenceImportTask == nil, let project else { return }
        let projectURL = project.url
        let paths = referencesToImport(for: projectURL)
        guard !paths.isEmpty else { return }
        // Checked again on the file the copy opens (importReference).
        let named = fileNamedInputs
        referenceImportTask = Task { [weak self] in
            let results = await Task.detached(priority: .userInitiated) { () -> [String: Result<String, Error>] in
                var results: [String: Result<String, Error>] = [:]
                for path in paths {
                    results[path] = Result {
                        let copy = try ProjectFiles.importReference(path, into: projectURL, inside: named[path])
                        ProjectFiles.importImageSidecars(of: path, toCopy: copy)
                        return copy
                    }
                }
                return results
            }.value
            guard let self else { return }
            self.referenceImportTask = nil
            // Opened another project meanwhile: its own save handles it.
            guard self.project?.url == projectURL else { return }
            var failure: Error?
            for case let (path, .failure) in results {
                self.failedReferenceImports.insert(projectURL.path + "\n" + path)
            }
            func copy(of path: String) -> String {
                switch results[path] {
                case .success(let copy)?: return copy
                case .failure(let error)?: failure = error; return path
                case nil: return path
                }
            }
            if let path = self.firstFramePath, case let new = copy(of: path), new != path { self.firstFramePath = new }
            if let path = self.lastFramePath, case let new = copy(of: path), new != path { self.lastFramePath = new }
            if let path = self.forcedAudioPath, case let new = copy(of: path), new != path { self.forcedAudioPath = new }
            for index in self.referenceImages.indices {
                let path = self.referenceImages[index].path
                let new = copy(of: path)
                if new != path { self.referenceImages[index].path = new }
            }
            // An image edit's pictures; one added again from where it was
            // before (the same file, so the same copy) stays once.
            var editReferences: [String] = []
            for path in self.imageEditReferences.map({ copy(of: $0) }) where !editReferences.contains(path) {
                editReferences.append(path)
            }
            if editReferences != self.imageEditReferences { self.imageEditReferences = editReferences }
            let clips = self.customClips.map { $0.mappingPaths { copy(of: $0) } }
            if clips != self.customClips { self.customClips = clips }
            if let failure {
                self.projectMessage = String(localized: "参照ファイルをプロジェクトにコピーできませんでした（詳細: \(failure.localizedDescription)）")
            }
            // Not importing again: a failed copy would just be retried (and
            // later autosaves skip it - failedReferenceImports).
            self.saveProjectIfChanged(importingReferences: false)
        }
    }

    /// Moves a finished temp video into the project under its date/seed
    /// name and writes its record next to it. Returns the new location.
    func storeInProject(videoAt tempURL: URL, projectURL: URL, record: ProjectVideoRecord,
                        completedAt: Date, seed: UInt64, folder: URL? = nil) -> URL? {
        storeInProject(videoAt: tempURL, projectURL: projectURL, record: record, completedAt: completedAt,
                       label: "seed\(seed)", folder: folder)
    }

    /// As above, named "<date>_<label>" ("decoded" for a video decoded from latents).
    func storeInProject(videoAt tempURL: URL, projectURL: URL, record: ProjectVideoRecord,
                        completedAt: Date, label: String, folder: URL? = nil) -> URL? {
        // A つなげて生成's clips go in their own folder; the joined video is
        // the one in the project's list.
        let folder = folder ?? projectURL
        let base = ProjectFiles.videoBaseName(completedAt: completedAt, label: label, in: folder)
        let destination = folder.appendingPathComponent(base + ".mp4")
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try FileManager.default.moveItem(at: tempURL, to: destination)
        } catch {
            projectMessage = String(localized: "動画をプロジェクトに保存できませんでした（詳細: \(error.localizedDescription)）")
            return nil
        }
        // Its latents, for continuing it; a video without them just can't be.
        let latent = ProjectFiles.latentURL(for: tempURL)
        if FileManager.default.fileExists(atPath: latent.path) {
            try? FileManager.default.moveItem(at: latent, to: ProjectFiles.latentURL(for: destination))
        }
        do {
            var stored = record
            stored.video = destination.lastPathComponent
            try ProjectFiles.encoder.encode(stored)
                .write(to: folder.appendingPathComponent(base + ".json"), options: .atomic)
        } catch {
            projectMessage = String(localized: "動画をプロジェクトに保存できませんでした（詳細: \(error.localizedDescription)）")
            // Put the video back where the preview expects it; if even that
            // fails, keep it in the project as a video without a record.
            if (try? FileManager.default.moveItem(at: destination, to: tempURL)) != nil { return nil }
        }
        if project?.url == projectURL { reloadProjectVideos() }
        return destination
    }

    // MARK: Project videos

    /// Shows a saved video in the preview.
    func showProjectVideo(_ video: ProjectVideo) {
        guard !isGenerating else { return }
        deleteTemporaryPreview()
        resultURL = video.url
        lastResult = video.record.map { ResolvedResult(record: $0) }
        if let profile = video.record.flatMap({ SizeProfile(rawValue: $0.draft.sizeProfile) }) {
            resultAspectRatio = CGFloat(profile.dimensions.width) / CGFloat(profile.dimensions.height)
        }
        if let url = resultURL { loadActualDuration(for: url) }
    }

    /// Puts a saved video's request back into the form with its seed
    /// pinned, so generating makes the same video.
    func restoreProjectVideo(_ video: ProjectVideo) {
        guard let record = video.record, let project else { return }
        if record.isDecodedFromLatents {
            projectMessage = Self.decodedLatentsNotice
            return
        }
        var draft = record.draft
        draft.seedFixed = true
        draft.seed = record.seed
        // Text conditioning made elsewhere is not kept: the form's prompt
        // stays, and the rest of the settings come back.
        if record.externalConditioning != nil {
            draft.prompt = prompt
            projectMessage = ExternalConditioningRecord.restoreNotice
        }
        // The record is a file in the folder, which anyone could have written.
        noteInputsNamedOnDisk(draft.inputPaths(in: project.url), for: project.url, keeping: formInputPaths)
        let missing = applyDraft(draft, projectURL: project.url)
        if !missing.isEmpty {
            let names = missing.map { URL(fileURLWithPath: $0).lastPathComponent }.joined(separator: ", ")
            projectMessage = String(localized: "登録されていない追加モデル（LoRA）は使えません: \(names)")
        }
    }

    /// Moves the video and its record to the Trash (recoverable).
    func deleteProjectVideo(_ video: ProjectVideo) {
        let record = video.url.deletingPathExtension().appendingPathExtension("json")
        let clips = chainFolder(of: video)
        do {
            if let clips { try FileManager.default.trashItem(at: clips, resultingItemURL: nil) }
            try FileManager.default.trashItem(at: video.url, resultingItemURL: nil)
            if FileManager.default.fileExists(atPath: record.path) {
                try FileManager.default.trashItem(at: record, resultingItemURL: nil)
            }
            let latent = ProjectFiles.latentURL(for: video.url)
            if FileManager.default.fileExists(atPath: latent.path) {
                try FileManager.default.trashItem(at: latent, resultingItemURL: nil)
            }
            if continuation?.videoURL == video.url { continuation = nil }
            if resultURL == video.url { resultURL = nil; lastResult = nil }
        } catch {
            projectMessage = String(localized: "動画を削除できませんでした（詳細: \(error.localizedDescription)）")
        }
        reloadProjectVideos()
    }

    /// Adds a video as a reference: switches the form to 参照画像・動画・音声.
    /// A temp result (no project open) is copied first, since the next
    /// generation would delete it.
    func useVideoAsReference(_ url: URL) {
        var path = url.path
        if project == nil && isTemporaryResult(url) {
            let folder = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("H3cApp-references", isDirectory: true)
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let copy = folder.appendingPathComponent(url.lastPathComponent)
            try? FileManager.default.removeItem(at: copy)
            if (try? FileManager.default.copyItem(at: url, to: copy)) != nil { path = copy.path }
        }
        creationMethod = .image
        imageInputMode = .referenceImage
        if !referenceImages.contains(where: { $0.path == path }) {
            referenceImages.append(H3ReferenceInput(kind: .video, path: path))
        }
    }

    func isTemporaryResult(_ url: URL) -> Bool {
        (url.lastPathComponent.hasPrefix("H3cApp_") || url.lastPathComponent.hasPrefix("h3c-app_"))
            && url.standardizedFileURL.path.hasPrefix(URL(fileURLWithPath: NSTemporaryDirectory()).standardizedFileURL.path)
    }

    static var appVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev"
    }
}

extension ResolvedResult {
    /// A saved video's record as a result, for the preview and 使用した設定.
    init(record: ProjectVideoRecord) {
        let draft = record.draft
        let profile = SizeProfile(rawValue: draft.sizeProfile) ?? defaultSizeProfile
        let method = CreationMethod(rawValue: draft.creationMethod) ?? .text
        self.init(
            prompt: draft.prompt,
            creationMethod: method,
            imageInputMode: method == .image ? ImageInputMode(rawValue: draft.imageInputMode) : nil,
            sizeProfile: profile,
            requestedSeconds: draft.seconds,
            requestedFrames: Int(h3AlignedFrameCount(seconds: Double(draft.seconds))),
            actualFrameCount: record.actualFrameCount,
            fps: record.fps,
            actualDurationSeconds: nil,
            steps: draft.steps,
            denoiseReuse: draft.denoiseReuse,
            effectiveDenoiseReuse: record.effectiveDenoiseReuse,
            ditLayers: draft.ditLayers,
            ditLayerOrder: DitLayerOrder(stored: draft.ditLayerOrder),
            computeMode: ComputeMode(rawValue: draft.computeMode) ?? .attentionCache,
            speedMode: SpeedMode(rawValue: draft.speedMode) ?? .quality,
            fastAttention: draft.fastAttention,
            ccvAttentionCalls: record.ccvAttentionCalls,
            ccvAttentionDirectCalls: record.ccvAttentionDirectCalls,
            solTau: draft.solTau,
            weightSource: record.weightSource,
            clipWeightSources: record.clipWeightSources,
            seed: UInt64(record.seed) ?? 0,
            seedWasRandom: record.seedWasRandom,
            loras: draft.loras.map {
                ResolvedLoRA(name: URL(fileURLWithPath: $0.path).deletingPathExtension().lastPathComponent,
                             path: $0.path, strength: $0.strength)
            },
            sampling: .init(recordName: record.sampler, audioShift: Float(record.audioSigmaShift ?? 0)),
            references: referenceNames(draft),
            deviceLine: record.deviceLine,
            completedAt: record.completedAt,
            generationSeconds: record.generationSeconds,
            forcedAudio: draft.forcedAudio.map { URL(fileURLWithPath: $0).lastPathComponent },
            forcedAudioOffset: draft.forcedAudioOffset ?? 0,
            continuedFrom: draft.continueFrom.map { URL(fileURLWithPath: $0).lastPathComponent },
            continueFrames: draft.continueFrames ?? continuationFrames,
            chained: draft.chained ?? false,
            joinedClipCount: record.joinedClips?.count,
            importedFrom: record.importedFrom,
            upscaledFrom: record.upscaledFrom,
            upscaler: record.upscaler.flatMap(VideoUpscaler.init(rawValue:)),
            upscaleFactor: record.upscaleFactor.flatMap(UpscaleFactor.init(rawValue:)),
            upscaleStrength: record.upscaleStrength.flatMap(OpenH3Strength.init(rawValue:)),
            upscaleWindow: record.upscaleWindowFrames.map {
                SeedVR2VideoWindow(windowFrames: $0, overlapFrames: record.upscaleOverlapFrames ?? 0, blend: record.upscaleBlend ?? false)
            },
            plannedClipCount: record.chainPlannedClips,
            chainClipFrames: (draft.chained ?? false) ? (draft.chainClipFrames ?? defaultChainClipLength.frames) : nil,
            clipPrompts: (draft.chained ?? false) ? draft.clipPrompts : nil,
            clipReferences: (draft.chained ?? false) ? draft.clipReferences : nil,
            customClips: (draft.chained ?? false) && (draft.chainCustom ?? false) ? draft.customClips : nil,
            modelFamily: draft.modelFamily,
            textEncoder: draft.textEncoder,
            codecopsd: record.codecopsdRun,
            requestedCodecOPSD: draft.codecopsd ?? false,
            requestedPikaCodecOPSD: draft.codecopsdPika ?? false,
            requestedCorrection: draft.codecopsdCorrection ?? false,
            externalConditioning: record.externalConditioning,
            decodedLatents: record.decodedLatents)
    }
}

/// File names of the inputs a draft's mode actually uses.
func referenceNames(_ draft: ProjectDraft) -> [String] {
    guard draft.creationMethod == CreationMethod.image.rawValue else { return [] }
    if draft.imageInputMode == ImageInputMode.firstLastFrame.rawValue {
        return [draft.firstFrame, draft.lastFrame].compactMap { $0 }.map { URL(fileURLWithPath: $0).lastPathComponent }
    }
    return draft.references.map { reference in
        let name = URL(fileURLWithPath: reference.path).lastPathComponent
        guard reference.kind == H3ReferenceKind.refmod.storedName else { return name }
        var details: [String] = ["RefMod"]
        if let member = reference.member { details.append(String(localized: "\(member + 1)番目")) }
        if let strength = reference.strength, strength != 1 {
            details.append(String(localized: "強さ \(String(format: "%.2f", strength))"))
        }
        return name + "（" + details.joined(separator: "、") + "）"
    }
}
