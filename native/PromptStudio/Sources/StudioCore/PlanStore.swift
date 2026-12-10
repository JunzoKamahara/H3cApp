import Foundation

/// The helper's own files (6): one JSON file per prompt item under its own
/// folder. Never H3cApp's project files. Writes replace the file
/// atomically; a file from a newer version of the app is read but never
/// written back; a file that cannot be read is reported and left alone.
public final class PlanStore: @unchecked Sendable {
    public let folder: URL

    public struct Loaded: Sendable {
        public var items: [PromptItem]
        /// Files read from a newer schema: shown, not saved over.
        public var readOnly: Set<UUID>
        /// Files that could not be read, with the reason.
        public var problems: [(file: String, reason: String)]
    }

    public enum StoreError: LocalizedError {
        case newerSchema(Int)
        public var errorDescription: String? {
            switch self {
            case .newerSchema(let version):
                return "このファイルは新しい版のアプリの形式（\(version)）なので、上書きしません。"
            }
        }
    }

    /// ~/Library/Application Support/H3cApp Prompt Helper/Prompts by default.
    public static var defaultFolder: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("H3cApp Prompt Helper", isDirectory: true)
            .appendingPathComponent("Prompts", isDirectory: true)
    }

    public init(folder: URL = PlanStore.defaultFolder) {
        self.folder = folder
    }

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

    func url(for id: UUID) -> URL {
        folder.appendingPathComponent(id.uuidString + ".json")
    }

    public func loadAll() -> Loaded {
        var loaded = Loaded(items: [], readOnly: [], problems: [])
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        for name in names.sorted() where name.hasSuffix(".json") {
            let file = folder.appendingPathComponent(name)
            do {
                let data = try Data(contentsOf: file)
                let item = try Self.decoder.decode(PromptItem.self, from: data)
                if item.schemaVersion > PromptItem.currentSchemaVersion { loaded.readOnly.insert(item.id) }
                loaded.items.append(item)
            } catch {
                loaded.problems.append((name, "\(error)"))
            }
        }
        loaded.items.sort { $0.updatedAt > $1.updatedAt }
        return loaded
    }

    public func save(_ item: PromptItem) throws {
        if item.schemaVersion > PromptItem.currentSchemaVersion {
            throw StoreError.newerSchema(item.schemaVersion)
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Self.encoder.encode(item).write(to: url(for: item.id), options: .atomic)
    }

    public func delete(_ id: UUID) throws {
        let file = url(for: id)
        if FileManager.default.fileExists(atPath: file.path) {
            try FileManager.default.trashItem(at: file, resultingItemURL: nil)
        }
    }

    /// The item as JSON, for "JSON を出力".
    public static func exportData(_ item: PromptItem) throws -> Data {
        try encoder.encode(item)
    }
}

/// The clip plans, one JSON file each, beside the prompts (same rules as
/// PlanStore: atomic writes, newer schemas not written back, unreadable
/// files reported and left alone, deletion to the Trash).
public final class ClipStore: @unchecked Sendable {
    public let folder: URL

    public static var defaultFolder: URL {
        PlanStore.defaultFolder.deletingLastPathComponent().appendingPathComponent("ClipProjects", isDirectory: true)
    }

    public init(folder: URL = ClipStore.defaultFolder) { self.folder = folder }

    func url(for id: UUID) -> URL { folder.appendingPathComponent(id.uuidString + ".json") }

    public func loadAll() -> (projects: [ClipProject], readOnly: Set<UUID>, problems: [String]) {
        var projects: [ClipProject] = []
        var readOnly = Set<UUID>()
        var problems: [String] = []
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        for name in names.sorted() where name.hasSuffix(".json") {
            do {
                let project = try PlanStore.decoder.decode(ClipProject.self,
                                                           from: Data(contentsOf: folder.appendingPathComponent(name)))
                if project.schemaVersion > ClipProject.currentSchemaVersion { readOnly.insert(project.id) }
                projects.append(project)
            } catch {
                problems.append("\(name): \(error)")
            }
        }
        return (projects.sorted { $0.updatedAt > $1.updatedAt }, readOnly, problems)
    }

    public func save(_ project: ClipProject) throws {
        if project.schemaVersion > ClipProject.currentSchemaVersion {
            throw PlanStore.StoreError.newerSchema(project.schemaVersion)
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var current = project
        current.schemaVersion = ClipProject.currentSchemaVersion
        try PlanStore.encoder.encode(current).write(to: url(for: project.id), options: .atomic)
    }

    public func delete(_ id: UUID) throws {
        let file = url(for: id)
        if FileManager.default.fileExists(atPath: file.path) {
            try FileManager.default.trashItem(at: file, resultingItemURL: nil)
        }
    }
}
