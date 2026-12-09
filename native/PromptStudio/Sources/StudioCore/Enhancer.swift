import Foundation

public struct LLMMessage: Codable, Equatable, Sendable {
    public enum Role: String, Codable, Sendable { case system, user, assistant }
    public var role: Role
    public var content: String
    public init(_ role: Role, _ content: String) {
        self.role = role
        self.content = content
    }
}

public struct Sampling: Codable, Equatable, Sendable {
    public var temperature: Double
    public var topP: Double
    public var topK: Int
    public var seed: UInt64
    public var maxTokens: Int

    /// Qwen3-VL-Instruct's own defaults (generation_config.json).
    public static let qwenDefault = Sampling(temperature: 0.7, topP: 0.8, topK: 20,
                                             seed: 1, maxTokens: 1536)

    public init(temperature: Double, topP: Double, topK: Int, seed: UInt64, maxTokens: Int) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.seed = seed
        self.maxTokens = maxTokens
    }
}

public struct LLMRequest: Sendable {
    public var messages: [LLMMessage]
    public var sampling: Sampling
    public init(messages: [LLMMessage], sampling: Sampling) {
        self.messages = messages
        self.sampling = sampling
    }
}

public struct LLMReply: Sendable {
    public enum Stop: String, Sendable { case end, length, cancel }
    public var text: String
    public var stop: Stop
    public var seconds: Double
    public init(text: String, stop: Stop, seconds: Double) {
        self.text = text
        self.stop = stop
        self.seconds = seconds
    }
}

/// Where text comes from (3.1, LLMProviders). The writer only returns text;
/// it never calls H3cApp (4.1).
public protocol LLMProvider: Sendable {
    /// For the candidate's record: provider kind, model, revision.
    var record: (provider: String, model: String, revision: String?) { get }
    /// Whether it takes earlier turns (an assistant reply and a user's
    /// answer to it); the native worker takes one system and one user turn.
    var takesTurns: Bool { get }
    func complete(_ request: LLMRequest) async throws -> LLMReply
}

/// Makes a candidate for a prompt item (4.1): the template, the writer,
/// reading the reply (one repair, or with a one-turn writer one retry with
/// another seed), the checks. A failure becomes a candidate with its error
/// and the raw reply; the user's text and the accepted prompt are never
/// touched here.
public enum Enhancer {
    static let repairText = "Your reply was not a JSON object with exactly the keys the instruction names, each a string. Reply again with that JSON object only."

    public static func candidate(for item: PromptItem, provider: LLMProvider?,
                                 sampling: Sampling) async -> PromptCandidate {
        let quoted = QuotedText.spans(in: item.original)
        if item.level == .original || provider == nil {
            let text = item.original
            return PromptCandidate(level: item.level, templateID: "original", templateHash: "",
                                   writer: nil, fields: nil, text: text,
                                   failedChecks: text.isEmpty ? ["empty"] : [],
                                   error: provider == nil && item.level != .original
                                       ? "書き手（LLM）が選ばれていません" : nil)
        }
        let provider = provider!
        let template = Templates.template(for: item)
        let record = WriterRecord(provider: provider.record.provider, model: provider.record.model,
                                  revision: provider.record.revision,
                                  temperature: sampling.temperature, topP: sampling.topP,
                                  topK: sampling.topK, seed: sampling.seed)
        var messages = [LLMMessage(.system, template.systemText),
                        LLMMessage(.user, Templates.userText(for: item))]
        let began = Date()
        var raw = ""
        var parsed: Result<[String: String], ReplyParser.Failure> = .failure(.notJSON)
        do {
            let reply = try await provider.complete(LLMRequest(messages: messages, sampling: sampling))
            raw = reply.text
            parsed = ReplyParser.parse(raw, keys: template.keys)
            if case .failure = parsed, reply.stop != .cancel {
                var second = sampling
                if provider.takesTurns {
                    messages += [LLMMessage(.assistant, raw), LLMMessage(.user, repairText)]
                } else {
                    second.seed &+= 1
                }
                let retry = try await provider.complete(LLMRequest(messages: messages, sampling: second))
                raw = retry.text
                parsed = ReplyParser.parse(raw, keys: template.keys)
            }
        } catch {
            return PromptCandidate(level: item.level, templateID: template.id,
                                   templateHash: template.hash, writer: record, fields: nil,
                                   text: nil, failedChecks: [], rawReply: raw.isEmpty ? nil : raw,
                                   error: (error as? LocalizedError)?.errorDescription ?? "\(error)",
                                   seconds: Date().timeIntervalSince(began))
        }
        let seconds = Date().timeIntervalSince(began)
        guard case .success(let values) = parsed else {
            let reason: String
            if case .failure(let failure) = parsed { reason = failure.rawValue } else { reason = "unknown" }
            return PromptCandidate(level: item.level, templateID: template.id,
                                   templateHash: template.hash, writer: record, fields: nil,
                                   text: nil, failedChecks: [reason], rawReply: raw,
                                   error: "返事を読めませんでした（\(reason)）。元の文はそのままです。",
                                   seconds: seconds)
        }
        let fields: CandidateFields
        let text: String
        let failed: [String]
        var cleanups: [String] = []
        if template.keys == Templates.translationKeys {
            let f = TranslationFields(english: values["english"]!, summaryJa: values["summary_ja"]!)
            fields = .translation(f)
            text = f.english
            failed = TranslationChecks.check(f, quoted: quoted)
        } else if template.keys == Templates.imageKeys {
            var f = ImageFields(expandedCaption: values["expanded_caption"]!,
                                aspectRatio: values["aspect_ratio"]!, summaryJa: values["summary_ja"]!)
            let (caption, changed) = QuotedText.normalizeQuotes(f.expandedCaption, spans: quoted)
            if changed { f.expandedCaption = caption; cleanups.append("quotes_normalized") }
            fields = .image(f)
            text = f.expandedCaption
            failed = ImageChecks.check(f, quoted: quoted)
        } else {
            let written = VideoFields(description: values["integrated_multimodal_description"]!,
                                      soundscape: values["overall_soundscape"]!,
                                      music: values["non_diegetic_music"]!,
                                      summaryJa: values["summary_ja"]!)
            var f = VideoChecks.cleaned(written, mode: item.mode, seconds: item.seconds)
            if f.description != written.description { cleanups.append("alignment_line_removed") }
            let (description, changed) = QuotedText.normalizeQuotes(f.description, spans: quoted)
            if changed { f.description = description; cleanups.append("quotes_normalized") }
            fields = .video(f)
            text = VideoChecks.assemble(f, mode: item.mode, seconds: item.seconds)
            failed = VideoChecks.check(f, mode: item.mode, level: item.level,
                                       seconds: item.seconds, quoted: quoted)
                + (item.writingMethod == .ryko ? RykoChecks.video(f) : [])
        }
        return PromptCandidate(level: item.level, templateID: template.id,
                               templateHash: template.hash, writer: record, fields: fields,
                               text: text, failedChecks: failed, seconds: seconds,
                               cleanups: cleanups.isEmpty ? nil : cleanups)
    }
}
