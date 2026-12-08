import Foundation

/// Has the writer turn a story into a clip plan (5.1): settings, a common
/// prompt and 2 to 6 clips; reads and checks the reply. A reply that cannot
/// be read gets one repair (or one retry for a one-turn writer); then the
/// plan stays as it was.
public enum ClipPlanner {
    /// Version 6 of tools/prompt_h3/templates (A.15): no common_prompt; the app joins style and
    /// characters itself, so no place or action gets in front of every clip.
    public static let keys = ["style", "characters", "setting", "sound", "clips", "summary_ja"]

    public static let template: PromptTemplate = {
        let text = Templates.resource("clip_plan_instruction") + """

        ## How to reply

        Reply with one JSON object and nothing else: no Markdown fence, no text before or after it. It has exactly these six keys: "style", "characters", "setting", "sound" and "summary_ja", each a string, and "clips", a list of objects with the keys "title", "seconds", "connection" and "prompt".

        """
        return PromptTemplate(id: "clip-plan", version: "6", systemText: text, keys: keys)
    }()

    public static func userText(_ project: ClipProject) -> String {
        "target length: \(project.targetSeconds) seconds\n\nThe user's story:\n\(project.story)"
    }

    public struct Plan: Equatable, Sendable {
        public var bible: ClipBible
        public var commonPrompt: String
        public var clips: [ClipSpec]
        public var summaryJa: String
    }

    public enum Failure: String, Error, Sendable {
        case notJSON = "not_json", wrongShape = "wrong_shape"
    }

    public static func parse(_ reply: String) -> Result<Plan, Failure> {
        var body = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        if let fenced = body.wholeMatch(of: /```(?:json)?\s*(?<inner>(?s:.*?))\s*```/) { body = String(fenced.inner) }
        guard let data = body.data(using: .utf8), let object = try? JSONSerialization.jsonObject(with: data) else {
            return .failure(.notJSON)
        }
        // A text field may come as a list of sentences (the 4B does that
        // now and then): joined, not refused.
        func text(_ value: Any?) -> String? {
            if let string = value as? String { return string }
            if let list = value as? [String] { return list.joined(separator: " ") }
            return nil
        }
        guard let dictionary = object as? [String: Any], Set(dictionary.keys) == Set(keys),
              let style = text(dictionary["style"]), let characters = text(dictionary["characters"]),
              let setting = text(dictionary["setting"]), let sound = text(dictionary["sound"]),
              let summary = text(dictionary["summary_ja"]),
              let list = dictionary["clips"] as? [[String: Any]], !list.isEmpty else {
            return .failure(.wrongShape)
        }
        var clips: [ClipSpec] = []
        for (index, item) in list.enumerated() {
            guard let prompt = item["prompt"] as? String else { return .failure(.wrongShape) }
            let seconds = (item["seconds"] as? NSNumber)?.intValue ?? Int(item["seconds"] as? String ?? "") ?? 5
            let connection = index == 0 ? ClipConnection.continuation
                : ClipConnection(rawValue: item["connection"] as? String ?? "") ?? .continuation
            clips.append(ClipSpec(title: item["title"] as? String ?? "クリップ \(index + 1)",
                                  seconds: min(max(seconds, 3), 15), connection: connection, prompt: prompt))
        }
        let bible = ClipBible(style: style, characters: characters, setting: setting, sound: sound)
        return .success(Plan(bible: bible, commonPrompt: assembleCommon(bible), clips: clips, summaryJa: summary))
    }

    /// What goes in front of every clip: the style, then how the people
    /// look (5.4 (b)). The place and the action belong to each clip.
    public static func assembleCommon(_ bible: ClipBible) -> String {
        var parts = [sentence(bible.style)]
        let characters = bible.characters.trimmingCharacters(in: .whitespacesAndNewlines)
        let none = characters.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".")) == "none"
        if !characters.isEmpty && !none { parts.append(sentence(characters)) }
        return parts.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// Capital first, a full stop last, no "wearing none" (A.15: the 4B
    /// leaves the style without a stop, which ran it into the characters).
    static func sentence(_ text: String) -> String {
        var result = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacing(/,?\s*wearing none\b/, with: "")
            // "A black cat A shopkeeper ...": two descriptions run together.
            .replacing(/([a-z]) (A|An) (?=[a-z])/) { "\($0.1). \($0.2) " }
        guard let first = result.first else { return "" }
        result = first.uppercased() + result.dropFirst()
        if let last = result.last, !".!?".contains(last) { result += "." }
        return result
    }

    static let actionWords = /(?i)\b(stand|stands|standing|stood|walk|walks|walking|run|runs|running|sit|sits|sitting|move|moves|moving|movement|look|looks|looking|hold|holds|holding|rise|rises|rising|wake|wakes|waking|turn|turns|turning|enter|enters|entering|open|opens|wait|waits|waiting|carry|carries|drink|drinks|say|says|speak|speaks|pans|panning|zoom|zooms|tracking|cut|still|motionless|faces|facing|gazes|gazing|watches|watching)\b/
    static let stopWords: Set<String> = ["with", "from", "into", "that", "this", "their", "there", "where", "which",
                                         "while", "under", "over", "night", "evening", "light", "soft", "dark",
                                         "small", "large", "gray", "grey", "blue", "green", "greens", "brown",
                                         "browns", "golden", "gold", "white", "black", "warm", "cool", "tones",
                                         "colors", "muted", "amber", "sepia", "silver", "bright"]

    /// Traits from the instruction's own examples and trait list that a
    /// small writer copies into a story that has none of them (A.15: "a
    /// girl wearing a fox mask", "a samurai with a missing eye"): the
    /// English phrase, and the Japanese that would justify it.
    static let exampleTraits: [(english: Regex<Substring>, japanese: Regex<Substring>)] = [
        (/(?i)three-eyed/, /三つ目/), (/(?i)horned/, /角/), (/(?i)missing eye|one-eyed/, /片目|隻眼/),
        (/(?i)\bmask\b/, /面|マスク|仮面/),
    ]

    /// Action or camera words in the common text (it should only say how
    /// things look), and words of the story's places in it.
    public static func commonWarnings(_ common: String, setting: String) -> [String] {
        var failed: [String] = []
        if common.firstMatch(of: actionWords) != nil { failed.append("action_in_common") }
        let lower = common.lowercased()
        let places = setting.lowercased().matches(of: /[a-z]{4,}/).map { String($0.0) }.filter { !stopWords.contains($0) }
        if places.contains(where: { word in lower.matches(of: /[a-z]+/).contains { String($0.0) == word } }) {
            failed.append("place_in_common")
        }
        return failed
    }

    /// The plan's warnings (shown, not blocking): length, number of clips,
    /// English prose, the user's quoted text kept.
    public static func check(_ plan: Plan, story: String, targetSeconds: Int) -> [String] {
        var failed: [String] = []
        if !(2...6).contains(plan.clips.count) { failed.append("clip_count") }
        let total = ClipMath.totalSeconds(plan.clips)
        if abs(total - Double(targetSeconds)) > max(3, Double(targetSeconds) * 0.3) { failed.append("length_off_target") }
        let texts = [plan.commonPrompt] + plan.clips.map(\.prompt)
        let all = texts.joined(separator: "\n")
        let prose = all.replacing(VideoChecks.spokenPattern, with: "").replacing(VideoChecks.quotedEnglish, with: "")
        if prose.firstMatch(of: VideoChecks.cjk) != nil { failed.append("not_english_outside_quotes") }
        let quoted = QuotedText.spans(in: story)
        if quoted.contains(where: { !all.contains($0) }) { failed.append("quoted_text_not_verbatim") }
        if plan.clips.contains(where: { $0.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) {
            failed.append("clip_prompt_empty")
        }
        if plan.summaryJa.firstMatch(of: VideoChecks.cjk) == nil { failed.append("summary_not_japanese") }
        failed += commonWarnings(plan.commonPrompt, setting: plan.bible.setting)
        if exampleTraits.contains(where: { plan.bible.characters.firstMatch(of: $0.english) != nil
                                           && story.firstMatch(of: $0.japanese) == nil }) {
            failed.append("trait_not_in_story")
        }
        return failed
    }

    public struct Outcome: Sendable {
        public var plan: Plan?
        public var failedChecks: [String]
        public var rawReply: String?
        public var error: String?
        public var writer: WriterRecord
        public var seconds: Double
    }

    public static func plan(_ project: ClipProject, provider: LLMProvider, sampling: Sampling) async -> Outcome {
        let record = WriterRecord(provider: provider.record.provider, model: provider.record.model,
                                  revision: provider.record.revision, temperature: sampling.temperature,
                                  topP: sampling.topP, topK: sampling.topK, seed: sampling.seed)
        var messages = [LLMMessage(.system, template.systemText), LLMMessage(.user, userText(project))]
        let began = Date()
        var raw = ""
        var parsed: Result<Plan, Failure> = .failure(.notJSON)
        do {
            let reply = try await provider.complete(LLMRequest(messages: messages, sampling: sampling))
            raw = reply.text
            parsed = parse(raw)
            if case .failure = parsed, reply.stop != .cancel {
                var second = sampling
                if provider.takesTurns {
                    messages += [LLMMessage(.assistant, raw), LLMMessage(.user, Enhancer.repairText)]
                } else {
                    second.seed &+= 1
                }
                raw = try await provider.complete(LLMRequest(messages: messages, sampling: second)).text
                parsed = parse(raw)
            }
        } catch {
            return Outcome(plan: nil, failedChecks: [], rawReply: raw.isEmpty ? nil : raw,
                           error: (error as? LocalizedError)?.errorDescription ?? "\(error)",
                           writer: record, seconds: Date().timeIntervalSince(began))
        }
        switch parsed {
        case .success(let plan):
            return Outcome(plan: plan, failedChecks: check(plan, story: project.story, targetSeconds: project.targetSeconds),
                           rawReply: nil, error: nil, writer: record, seconds: Date().timeIntervalSince(began))
        case .failure(let failure):
            return Outcome(plan: nil, failedChecks: [failure.rawValue], rawReply: raw,
                           error: "プランの返事を読めませんでした（\(failure.rawValue)）。今のプランはそのままです。",
                           writer: record, seconds: Date().timeIntervalSince(began))
        }
    }
}
