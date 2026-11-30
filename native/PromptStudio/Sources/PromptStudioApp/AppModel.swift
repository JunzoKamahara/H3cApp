import AppKit
import Foundation
import LLMProviders
import Security
import SharedModels
import StudioCore

/// Which writer the user chose (8, 設定).
enum WriterKind: String, CaseIterable, Identifiable {
    case worker, openAI, mock
    var id: String { rawValue }
    var label: String {
        switch self {
        case .worker: return "ローカル（H3cApp と共有する Qwen3-VL）"
        case .openAI: return "OpenAI 互換のサーバー"
        case .mock: return "試し（決まった返事）"
        }
    }
}

/// The OpenAI-compatible server's key, in the Keychain only (9.4).
enum Keychain {
    static let service = "H3 Prompt Studio"

    static func read(_ account: String) -> String? {
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                    kSecAttrService as String: service,
                                    kSecAttrAccount as String: account,
                                    kSecReturnData as String: true]
        var result: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess,
              let data = result as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func write(_ account: String, _ value: String) {
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                    kSecAttrService as String: service,
                                    kSecAttrAccount as String: account]
        SecItemDelete(query as CFDictionary)
        guard !value.isEmpty else { return }
        var add = query
        add[kSecValueData as String] = Data(value.utf8)
        SecItemAdd(add as CFDictionary, nil)
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var items: [PromptItem] = []
    @Published var selection: UUID?
    @Published var readOnly: Set<UUID> = []
    @Published var problems: [String] = []
    @Published var busyItem: UUID?
    @Published var progress: String = ""
    @Published var sharedModels: [SharedModelStatus] = []
    @Published var message: String?

    // Settings (UserDefaults; the server key goes to the Keychain).
    @Published var writerKind: WriterKind { didSet { defaults.set(writerKind.rawValue, forKey: "writerKind"); dropProvider() } }
    @Published var workerPath: String { didSet { defaults.set(workerPath, forKey: "workerPath"); dropProvider() } }
    @Published var modelDirectory: String { didSet { defaults.set(modelDirectory, forKey: "modelDirectory"); dropProvider() } }
    @Published var extraFolders: String { didSet { defaults.set(extraFolders, forKey: "extraFolders") } }
    @Published var serverURL: String { didSet { defaults.set(serverURL, forKey: "serverURL"); dropProvider() } }
    @Published var serverModel: String { didSet { defaults.set(serverModel, forKey: "serverModel"); dropProvider() } }
    @Published var serverConsent: Bool { didSet { defaults.set(serverConsent, forKey: "serverConsent") } }
    @Published var temperature: Double { didSet { defaults.set(temperature, forKey: "temperature") } }

    let store: PlanStore
    private let defaults = UserDefaults.standard
    private var provider: LLMProvider?
    private var saveTasks: [UUID: Task<Void, Never>] = [:]

    /// H3_PROMPT_STUDIO_FOLDER moves the saved prompts (for trying the app
    /// without touching the usual ones).
    nonisolated static func defaultStore() -> PlanStore {
        if let path = ProcessInfo.processInfo.environment["H3_PROMPT_STUDIO_FOLDER"], !path.isEmpty {
            return PlanStore(folder: URL(fileURLWithPath: path, isDirectory: true))
        }
        return PlanStore()
    }

    init(store: PlanStore = AppModel.defaultStore()) {
        self.store = store
        let defaults = UserDefaults.standard
        writerKind = WriterKind(rawValue: defaults.string(forKey: "writerKind") ?? "") ?? .worker
        workerPath = defaults.string(forKey: "workerPath") ??
            (NSHomeDirectory() + "/H3cApp-models/prompt-l1/build/bin/h3_llm_worker")
        modelDirectory = defaults.string(forKey: "modelDirectory") ?? ""
        extraFolders = defaults.string(forKey: "extraFolders") ?? ""
        serverURL = defaults.string(forKey: "serverURL") ?? "http://127.0.0.1:8080"
        serverModel = defaults.string(forKey: "serverModel") ?? ""
        serverConsent = defaults.bool(forKey: "serverConsent")
        temperature = defaults.object(forKey: "temperature") as? Double ?? Sampling.qwenDefault.temperature
        reload()
        Task { await refreshModels() }
    }

    // MARK: items

    func reload() {
        let loaded = store.loadAll()
        items = loaded.items
        readOnly = loaded.readOnly
        problems = loaded.problems.map { "\($0.file): \($0.reason)" }
        if selection == nil { selection = items.first?.id }
    }

    func binding(for id: UUID) -> PromptItem? { items.first { $0.id == id } }

    func newItem() {
        var item = PromptItem()
        item.title = "新しいプロンプト"
        items.insert(item, at: 0)
        selection = item.id
        save(item)
    }

    func update(_ item: PromptItem) {
        guard let index = items.firstIndex(where: { $0.id == item.id }), items[index] != item else { return }
        var changed = item
        changed.updatedAt = Date()
        items[index] = changed
        scheduleSave(changed)
    }

    private func scheduleSave(_ item: PromptItem) {
        saveTasks[item.id]?.cancel()
        saveTasks[item.id] = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 400_000_000)
            guard !Task.isCancelled else { return }
            self?.save(item)
        }
    }

    func save(_ item: PromptItem) {
        guard !readOnly.contains(item.id) else { return }
        do { try store.save(item) } catch { message = "保存できません: \(error.localizedDescription)" }
    }

    func delete(_ id: UUID) {
        do {
            try store.delete(id)
            items.removeAll { $0.id == id }
            if selection == id { selection = items.first?.id }
        } catch { message = "削除できません: \(error.localizedDescription)" }
    }

    // MARK: writing

    var writerDescription: String {
        switch writerKind {
        case .worker:
            let name = URL(fileURLWithPath: modelDirectory).lastPathComponent
            return modelDirectory.isEmpty ? "ローカル（モデル未選択）" : "ローカル: \(name)"
        case .openAI: return "OpenAI 互換: \(serverModel) @ \(URL(string: serverURL)?.host ?? serverURL)"
        case .mock: return "試し"
        }
    }

    private func dropProvider() {
        (provider as? WorkerProvider)?.stop()
        provider = nil
    }

    private func makeProvider() throws -> LLMProvider {
        if let provider { return provider }
        let made: LLMProvider
        switch writerKind {
        case .mock:
            made = MockProvider(replies: Array(repeating: MockProvider.sampleVideoReply, count: 1000))
        case .openAI:
            guard serverConsent else {
                throw ProviderError.badReply("外部のサーバーに依頼文を送ることに、設定で同意してください")
            }
            guard let url = URL(string: serverURL), !serverModel.isEmpty else {
                throw ProviderError.badReply("設定でサーバーの URL とモデル名を入れてください")
            }
            made = OpenAICompatibleProvider(baseURL: url, model: serverModel,
                                            apiKey: Keychain.read(serverURL + " " + serverModel))
        case .worker:
            let status = sharedModels.first { $0.directory.path == modelDirectory }
            guard let status, status.isReady else {
                throw ProviderError.workerFailed("設定で、準備済みのモデルを選んでください")
            }
            guard FileManager.default.isExecutableFile(atPath: workerPath) else {
                throw ProviderError.workerFailed("ワーカー（h3_llm_worker）が見つかりません: \(workerPath)")
            }
            let worker = WorkerProvider(workerURL: URL(fileURLWithPath: workerPath),
                                        modelDirectory: status.directory,
                                        revision: status.model.revision)
            worker.onEvent = { [weak self] event, value in
                Task { @MainActor in
                    if event == "progress" { self?.progress = "\(value) トークン" }
                    if event == "started" { self?.progress = "プロンプト \(value) トークンを読んでいます" }
                }
            }
            made = worker
        }
        provider = made
        return made
    }

    func enhance(_ id: UUID) {
        guard busyItem == nil, let item = binding(for: id) else { return }
        let writer: LLMProvider?
        if item.level == .original {
            writer = nil
        } else {
            do { writer = try makeProvider() } catch {
                message = (error as? LocalizedError)?.errorDescription ?? "\(error)"
                return
            }
        }
        busyItem = id
        progress = "準備しています"
        var sampling = Sampling.qwenDefault
        sampling.temperature = temperature
        sampling.seed = UInt64.random(in: 1...UInt64(UInt32.max))
        Task {
            let candidate = await Enhancer.candidate(for: item, provider: writer, sampling: sampling)
            if var current = self.binding(for: id) {
                current.candidates.insert(candidate, at: 0)
                self.update(current)
            }
            if let error = candidate.error { self.message = error }
            self.busyItem = nil
            self.progress = ""
        }
    }

    func cancelWriting() {
        (provider as? WorkerProvider)?.cancelCurrent()
    }

    /// Lets the local LLM's memory go (9.2), before H3cApp generates.
    func stopWorker() {
        (provider as? WorkerProvider)?.stop()
        provider = nil
    }

    var workerRunning: Bool { (provider as? WorkerProvider)?.isRunning == true }

    func accept(_ candidate: PromptCandidate, in id: UUID) {
        guard var item = binding(for: id), let text = candidate.text else { return }
        item.accepted = AcceptedPrompt(text: text, fromCandidate: candidate.id)
        update(item)
    }

    func copyRendered(_ id: UUID) {
        guard let text = binding(for: id)?.rendered else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        message = "送る版をコピーしました"
    }

    func export(_ id: UUID) {
        guard let item = binding(for: id), let data = try? PlanStore.exportData(item) else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = (item.title.isEmpty ? "prompt" : item.title) + ".json"
        panel.allowedContentTypes = [.json]
        if panel.runModal() == .OK, let url = panel.url {
            do { try data.write(to: url, options: .atomic) } catch {
                message = "書き出せません: \(error.localizedDescription)"
            }
        }
    }

    // MARK: models

    var extraFolderURLs: [URL] {
        extraFolders.split(whereSeparator: \.isNewline).map {
            URL(fileURLWithPath: NSString(string: String($0).trimmingCharacters(in: .whitespaces)).expandingTildeInPath,
                isDirectory: true)
        }
    }

    func refreshModels() async {
        let fromApp = await SharedModelResolver.directoriesFromApp()
        let found = SharedModelResolver.scan(extraFolders: extraFolderURLs, appDirectories: fromApp)
        sharedModels = found
        if modelDirectory.isEmpty, let first = found.first(where: { $0.isReady }) {
            modelDirectory = first.directory.path
        }
    }
}
