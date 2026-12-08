import Foundation
import StudioCore

/// The native worker (tools/h3_llm_worker.c, L2): a process of its own that
/// loads a shared Qwen3-VL folder read-only, takes one request at a time as
/// a JSON line and answers with JSON lines. Started when first needed,
/// stopped with stop() (9.2: write, then let the memory go before H3cApp
/// generates). One system and one user turn per request.
public final class WorkerProvider: LLMProvider, @unchecked Sendable {
    public let workerURL: URL
    public let modelDirectory: URL
    public let revision: String?
    public let capacity: Int

    private let lock = NSLock()
    private var process: Process?
    private var input: FileHandle?
    private var buffer = Data()
    private var readyContinuation: CheckedContinuation<[String: Any], Error>?
    private var pending: [String: CheckedContinuation<[String: Any], Error>] = [:]
    private var currentID: String?
    private var counter = 0
    /// Called with ("progress", tokens) and similar, on a background thread.
    public var onEvent: (@Sendable (String, Int) -> Void)?
    public private(set) var readyInfo: [String: Any]?

    public init(workerURL: URL, modelDirectory: URL, revision: String?, capacity: Int = 4096) {
        self.workerURL = workerURL
        self.modelDirectory = modelDirectory
        self.revision = revision
        self.capacity = capacity
    }

    deinit { process?.terminate() }

    public var record: (provider: String, model: String, revision: String?) {
        ("worker", modelDirectory.lastPathComponent, revision)
    }
    public var takesTurns: Bool { false }

    public var isRunning: Bool {
        lock.withLock { process?.isRunning == true }
    }

    /// The running worker's process ID (for measuring its memory).
    public var processIdentifier: Int32? {
        lock.withLock { process?.isRunning == true ? process?.processIdentifier : nil }
    }

    /// Starts the worker and waits for its "ready" line.
    public func start() async throws {
        if isRunning { return }
        let process = Process()
        process.executableURL = workerURL
        process.arguments = ["--model", modelDirectory.path, "--capacity", String(capacity)]
        // h3_shaders.metal sits beside the worker.
        process.currentDirectoryURL = workerURL.deletingLastPathComponent()
        let stdin = Pipe(), stdout = Pipe(), stderr = Pipe()
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = stderr
        stdout.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            self?.received(data)
        }
        stderr.fileHandleForReading.readabilityHandler = { handle in _ = handle.availableData }
        process.terminationHandler = { [weak self] _ in self?.terminated() }
        lock.withLock {
            self.process = process
            self.input = stdin.fileHandleForWriting
            buffer = Data()
        }
        let info: [String: Any] = try await withCheckedThrowingContinuation { continuation in
            lock.withLock { readyContinuation = continuation }
            do { try process.run() } catch {
                lock.withLock { readyContinuation = nil }
                continuation.resume(throwing: ProviderError.workerFailed("起動できません: \(error.localizedDescription)"))
            }
        }
        lock.withLock { readyInfo = info }
    }

    /// Asks the worker to exit and waits for it (its memory goes back).
    public func stop() {
        let (process, input) = lock.withLock { (self.process, self.input) }
        guard let process, process.isRunning else { return }
        try? input?.write(contentsOf: Data("{\"type\": \"exit\"}\n".utf8))
        let deadline = Date().addingTimeInterval(10)
        while process.isRunning && Date() < deadline { usleep(20_000) }
        if process.isRunning { process.terminate() }
    }

    /// Stops the request being written, between two tokens.
    public func cancelCurrent() {
        let (id, input) = lock.withLock { (currentID, self.input) }
        guard let id else { return }
        try? input?.write(contentsOf: Self.line(["type": "cancel", "id": id]))
    }

    public func complete(_ request: LLMRequest) async throws -> LLMReply {
        try await start()
        let system = request.messages.first { $0.role == .system }?.content
        guard let user = request.messages.last(where: { $0.role == .user })?.content else {
            throw ProviderError.badReply("依頼の文がありません")
        }
        let claimed: (String, FileHandle?)? = lock.withLock {
            if currentID != nil { return nil }
            counter += 1
            currentID = "r\(counter)"
            return (currentID!, self.input)
        }
        guard let (id, input) = claimed else { throw ProviderError.busy }
        var message: [String: Any] = ["type": "generate", "id": id, "user": user,
                                      "max_new": request.sampling.maxTokens,
                                      "temperature": request.sampling.temperature,
                                      "top_p": request.sampling.topP,
                                      "top_k": request.sampling.topK,
                                      "seed": request.sampling.seed]
        if let system { message["system"] = system }
        let began = Date()
        let result: [String: Any]
        do {
            result = try await withCheckedThrowingContinuation { continuation in
                lock.withLock { pending[id] = continuation }
                do { try input?.write(contentsOf: Self.line(message)) } catch {
                    lock.withLock { pending[id] = nil }
                    continuation.resume(throwing: ProviderError.workerFailed(error.localizedDescription))
                }
            }
        } catch {
            lock.withLock { currentID = nil }
            throw error
        }
        lock.withLock { currentID = nil }
        if (result["event"] as? String) == "error" {
            throw ProviderError.workerFailed(result["message"] as? String ?? "不明なエラー")
        }
        let stop: LLMReply.Stop
        switch result["stop"] as? String {
        case "length": stop = .length
        case "cancel": stop = .cancel
        default: stop = .end
        }
        return LLMReply(text: result["text"] as? String ?? "", stop: stop,
                        seconds: Date().timeIntervalSince(began))
    }

    static func line(_ object: [String: Any]) -> Data {
        var data = (try? JSONSerialization.data(withJSONObject: object)) ?? Data()
        data.append(0x0a)
        return data
    }

    private func received(_ data: Data) {
        if data.isEmpty { return }
        var lines: [[String: Any]] = []
        lock.lock()
        buffer.append(data)
        while let newline = buffer.firstIndex(of: 0x0a) {
            let line = buffer[buffer.startIndex..<newline]
            buffer.removeSubrange(buffer.startIndex...newline)
            if let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                lines.append(object)
            }
        }
        lock.unlock()
        for object in lines { handle(object) }
    }

    private func handle(_ object: [String: Any]) {
        let event = object["event"] as? String ?? ""
        let id = object["id"] as? String ?? ""
        lock.lock()
        var resume: (() -> Void)?
        switch event {
        case "ready":
            if let continuation = readyContinuation {
                readyContinuation = nil
                resume = { continuation.resume(returning: object) }
            }
        case "result":
            if let continuation = pending.removeValue(forKey: id) {
                resume = { continuation.resume(returning: object) }
            }
        case "error":
            if let continuation = pending.removeValue(forKey: id) {
                resume = { continuation.resume(returning: object) }
            } else if let continuation = readyContinuation {
                readyContinuation = nil
                var message = object["message"] as? String ?? "読み込めません"
                if (object["code"] as? String) == "gpu_busy" {
                    // The GPU lock shared with H3cApp (H6): it is generating,
                    // enlarging or making a RefMod, or another worker runs.
                    message = message.contains("another LLM worker")
                        ? "別のローカルの LLM が GPU を使っています（\(message)）"
                        : "H3cApp が GPU を使っています（生成・拡大などの最中です）。終わってから書かせてください"
                }
                resume = { continuation.resume(throwing: ProviderError.workerFailed(message)) }
            }
        default:
            break
        }
        let onEvent = self.onEvent
        lock.unlock()
        resume?()
        if event == "progress", let tokens = object["tokens"] as? Int { onEvent?("progress", tokens) }
        if event == "started" { onEvent?("started", object["prompt_tokens"] as? Int ?? 0) }
    }

    private func terminated() {
        lock.lock()
        let ready = readyContinuation
        let waiting = Array(pending.values)
        readyContinuation = nil
        pending = [:]
        currentID = nil
        process = nil
        input = nil
        lock.unlock()
        ready?.resume(throwing: ProviderError.workerFailed("ワーカーが終了しました"))
        for continuation in waiting {
            continuation.resume(throwing: ProviderError.workerFailed("ワーカーが終了しました"))
        }
    }
}
