import Foundation
import StudioCore

public enum ProviderError: LocalizedError {
    case busy
    case workerFailed(String)
    case http(Int, String)
    case badReply(String)

    public var errorDescription: String? {
        switch self {
        case .busy: return "前の依頼がまだ終わっていません"
        case .workerFailed(let message): return "ローカルの LLM: \(message)"
        case .http(let status, let body): return "LLM のサーバー: HTTP \(status) \(body.prefix(300))"
        case .badReply(let message): return "LLM の返事を読めません: \(message)"
        }
    }
}

/// Replies it is given, in turn; for tests and for trying the app without a
/// model.
public final class MockProvider: LLMProvider, @unchecked Sendable {
    private let lock = NSLock()
    private var replies: [String]
    public private(set) var requests: [LLMRequest] = []

    public init(replies: [String]) { self.replies = replies }

    public var record: (provider: String, model: String, revision: String?) { ("mock", "mock", nil) }
    public var takesTurns: Bool { true }

    public func complete(_ request: LLMRequest) async throws -> LLMReply {
        let text: String = lock.withLock {
            requests.append(request)
            return replies.isEmpty ? "" : replies.removeFirst()
        }
        return LLMReply(text: text, stop: .end, seconds: 0)
    }

    /// A reply that passes the video checks, for trying the app.
    public static let sampleVideoReply = """
    {"integrated_multimodal_description": "[Shot 1] Live-action, cinematic, a medium shot frames a leopard-headed warrior kneeling on the moss of a misty forest at dawn. He slowly rises to his full height, his bronze armor catching the pale light. The camera pushes in with small amplitude at slow speed toward his face.", "overall_soundscape": "Birdsong and a light wind through the leaves; the soft clink of armor as he stands.", "non_diegetic_music": "N/A", "summary_ja": "霧の森で豹頭の戦士がゆっくり立ち上がる場面です。カメラは顔へ少し寄ります。"}
    """
}

/// An OpenAI-compatible chat server (POST {base}/v1/chat/completions):
/// vLLM, an MLX server, another Mac (9.1). The prompt goes to that server,
/// so the app says where before it is used. The key, if any, comes from the
/// caller (the app keeps it in the Keychain).
public final class OpenAICompatibleProvider: LLMProvider, @unchecked Sendable {
    public let baseURL: URL
    public let model: String
    private let apiKey: String?

    public init(baseURL: URL, model: String, apiKey: String?) {
        self.baseURL = baseURL
        self.model = model
        self.apiKey = apiKey
    }

    public var record: (provider: String, model: String, revision: String?) {
        ("openai-compatible", model + " @ " + (baseURL.host ?? baseURL.absoluteString), nil)
    }
    public var takesTurns: Bool { true }

    public func complete(_ request: LLMRequest) async throws -> LLMReply {
        let url = baseURL.appendingPathComponent("v1/chat/completions")
        var http = URLRequest(url: url, timeoutInterval: 600)
        http.httpMethod = "POST"
        http.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let apiKey, !apiKey.isEmpty { http.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization") }
        let body: [String: Any] = [
            "model": model,
            "messages": request.messages.map { ["role": $0.role.rawValue, "content": $0.content] },
            "temperature": request.sampling.temperature,
            "top_p": request.sampling.topP,
            "max_tokens": request.sampling.maxTokens,
            "seed": request.sampling.seed,
        ]
        http.httpBody = try JSONSerialization.data(withJSONObject: body)
        let began = Date()
        let (data, response) = try await URLSession.shared.data(for: http)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            throw ProviderError.http(status, String(decoding: data, as: UTF8.self))
        }
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choice = (object["choices"] as? [[String: Any]])?.first,
              let message = choice["message"] as? [String: Any],
              let text = message["content"] as? String else {
            throw ProviderError.badReply("choices[0].message.content がありません")
        }
        let finish = choice["finish_reason"] as? String
        return LLMReply(text: text, stop: finish == "length" ? .length : .end,
                        seconds: Date().timeIntervalSince(began))
    }
}
