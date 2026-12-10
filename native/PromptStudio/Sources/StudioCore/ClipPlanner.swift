import Foundation

/// Has the writer turn a story into a clip plan (5.1): settings, a common
/// prompt and 2 to 6 clips; reads and checks the reply. A reply that cannot
/// be read gets one repair (or one retry for a one-turn writer); then the
/// plan stays as it was.
public enum ClipPlanner {
    /// Version 8 of tools/prompt_h3/templates (A.24): the characters one by one, and in each
    /// clip the ones it shows; the app puts the style in front of every clip and a character's
    /// looks only in front of the clips that show them.
    public static let keys = ["style", "characters", "setting", "sound", "clips", "summary_ja"]

    public static let template: PromptTemplate = makeTemplate(.official)
    /// The same plan with the concise style after Ryko's notes (clip_plan_ryko.md).
    public static let rykoTemplate: PromptTemplate = makeTemplate(.ryko)

    public static func template(for method: PromptMethod) -> PromptTemplate {
        method == .ryko ? rykoTemplate : template
    }

    static func makeTemplate(_ method: PromptMethod) -> PromptTemplate {
        let style = method == .ryko ? Templates.resource("clip_plan_ryko") : ""
        let text = Templates.resource("clip_plan_instruction") + style + """

        ## How to reply

        Reply with one JSON object and nothing else: no Markdown fence, no text before or after it. It has exactly these six keys: "style", "setting", "sound" and "summary_ja", each a string; "characters", a list of objects with the keys "name" and "looks"; and "clips", a list of objects with the keys "title", "seconds", "connection", "characters" (a list of names) and "prompt".

        """
        return PromptTemplate(id: method == .ryko ? "clip-plan-ryko" : "clip-plan", version: "8",
                              systemText: text, keys: keys)
    }

    public static func userText(_ project: ClipProject) -> String {
        "target length: \(project.targetSeconds) seconds\n\nThe user's story:\n\(project.story)"
    }

    public struct Plan: Equatable, Sendable {
        public var bible: ClipBible
        public var commonPrompt: String
        public var clips: [ClipSpec]
        public var summaryJa: String
        /// Names a clip gave that are not in the cast (dropped).
        public var unknownNames: [String] = []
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
              let style = text(dictionary["style"]),
              let setting = text(dictionary["setting"]), let sound = text(dictionary["sound"]),
              let summary = text(dictionary["summary_ja"]),
              let list = dictionary["clips"] as? [[String: Any]], !list.isEmpty else {
            return .failure(.wrongShape)
        }
        // The characters: a list of {name, looks}. A writer that wrote
        // them as one text (or a list of sentences) gets the plan of before:
        // everyone in front of every clip.
        var characters = ""
        var cast: [ClipCharacter] = []
        if let entries = dictionary["characters"] as? [Any], entries.allSatisfy({ $0 is [String: Any] }) {
            for case let entry as [String: Any] in entries {
                guard let looks = text(entry["looks"]) else { return .failure(.wrongShape) }
                cast.append(ClipCharacter(name: (text(entry["name"]) ?? "").trimmingCharacters(in: .whitespaces),
                                          looks: looks.trimmingCharacters(in: .whitespacesAndNewlines)))
            }
        } else if let joined = text(dictionary["characters"]) {
            characters = joined
        } else {
            return .failure(.wrongShape)
        }
        var unknown: [String] = []
        var clips: [ClipSpec] = []
        for (index, item) in list.enumerated() {
            guard let prompt = item["prompt"] as? String else { return .failure(.wrongShape) }
            // The clip's characters by name; with no list, the ones its
            // prompt names.
            var seen: [UUID] = []
            if let names = item["characters"] as? [Any] {
                for case let name as String in names {
                    if let found = cast.first(where: { sameName($0.name, name) }) {
                        if !seen.contains(found.id) { seen.append(found.id) }
                    } else {
                        unknown.append(name)
                    }
                }
            } else if let name = item["characters"] as? String, let found = cast.first(where: { sameName($0.name, name) }) {
                seen = [found.id]
            } else {
                seen = cast.filter { names(prompt, $0.name) }.map(\.id)
            }
            let seconds = (item["seconds"] as? NSNumber)?.intValue ?? Int(item["seconds"] as? String ?? "") ?? 5
            let connection = index == 0 ? ClipConnection.continuation
                : ClipConnection(rawValue: item["connection"] as? String ?? "") ?? .continuation
            clips.append(ClipSpec(title: item["title"] as? String ?? "クリップ \(index + 1)",
                                  seconds: min(max(seconds, 3), 15), connection: connection,
                                  cast: cast.filter { seen.contains($0.id) }.map(\.id), prompt: prompt))
        }
        let bible = ClipBible(style: style, characters: characters, cast: cast, setting: setting, sound: sound)
        return .success(Plan(bible: bible, commonPrompt: assembleCommon(bible), clips: clips, summaryJa: summary,
                             unknownNames: unknown))
    }

    /// "the Snowman" and "snowman" are one name.
    static func sameName(_ a: String, _ b: String) -> Bool {
        func key(_ s: String) -> String {
            s.lowercased().trimmingCharacters(in: .whitespacesAndNewlines).replacing(/^the\s+/, with: "")
        }
        return !key(a).isEmpty && key(a) == key(b)
    }

    /// Whether a clip's text names this character: every word of their
    /// name, each as written or as its plural or singular ("pups" for
    /// "pup"; "two students" needs "two", so "students" alone is not them).
    static func names(_ text: String, _ name: String) -> Bool {
        let words = name.lowercased().matches(of: /[a-z]+/).map { String($0.0) }
            .filter { !["the", "and", "of", "with"].contains($0) }
        guard !words.isEmpty else { return false }
        let found = Set(text.lowercased().matches(of: /[a-z]+/).map { String($0.0) })
        return words.allSatisfy { word in
            found.contains(word) || found.contains(word.hasSuffix("s") ? String(word.dropLast()) : word + "s")
        }
    }

    /// What goes in front of every clip: the style, and only for a plan
    /// without a cast, how everyone looks (5.4 (b), A.24). The place, the
    /// light and the action belong to each clip.
    public static func assembleCommon(_ bible: ClipBible) -> String {
        var parts = [sentence(bible.style)]
        let characters = bible.cast.isEmpty ? bible.characters.trimmingCharacters(in: .whitespacesAndNewlines) : ""
        let none = characters.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".")) == "none"
        if !characters.isEmpty && !none { parts.append(sentence(characters)) }
        return parts.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// Capital first, a full stop last, no "wearing none" (A.15: the 4B
    /// leaves the style without a stop, which ran it into the characters).
    public static func sentence(_ text: String) -> String {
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

    /// A time of day or weather: it holds for every clip when it is in the
    /// common text (R6: "dusk" in the style turned the morning clips amber).
    static let timeWords = /(?i)\b(dawn|sunrise|morning|noon|midday|afternoon|dusk|sunset|twilight|evening|night|nighttime|golden hour|daylight|moonlight|blizzard|snowstorm|rainstorm|storm)\b/

    /// Action or camera words in the common text (it should only say how
    /// things look), words of the story's places, and a time of day.
    public static func commonWarnings(_ common: String, setting: String) -> [String] {
        var failed: [String] = []
        if common.firstMatch(of: actionWords) != nil { failed.append("action_in_common") }
        if common.firstMatch(of: timeWords) != nil { failed.append("time_in_common") }
        let lower = common.lowercased()
        let places = setting.lowercased().matches(of: /[a-z]{4,}/).map { String($0.0) }.filter { !stopWords.contains($0) }
        if places.contains(where: { word in lower.matches(of: /[a-z]+/).contains { String($0.0) == word } }) {
            failed.append("place_in_common")
        }
        return failed
    }

    /// The plan's warnings (shown, not blocking): length, number of clips,
    /// English prose, the user's quoted text kept.
    public static func check(_ plan: Plan, story: String, targetSeconds: Int,
                             method: PromptMethod = .official) -> [String] {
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
        let looks = ([plan.bible.characters] + plan.bible.cast.map(\.looks)).joined(separator: " ")
        if exampleTraits.contains(where: { looks.firstMatch(of: $0.english) != nil
                                           && story.firstMatch(of: $0.japanese) == nil }) {
            failed.append("trait_not_in_story")
        }
        failed += castWarnings(plan.bible.cast, clips: plan.clips)
        if !plan.unknownNames.isEmpty { failed.append("unknown_character_in_clip") }
        if plan.bible.cast.isEmpty && !plan.bible.characters.isEmpty { failed.append("characters_not_listed") }
        // Looks go with every clip of the character; a voice there makes them talk in clips without a line.
        if plan.bible.cast.contains(where: { $0.looks.firstMatch(of: /(?i)\bvoices?\b/) != nil }) {
            failed.append("voice_in_looks")
        }
        if method == .ryko && RykoChecks.negativePhrasing(plan.clips.map(\.prompt) + plan.bible.cast.map(\.looks)
                                                          + [plan.bible.style, plan.bible.sound]) {
            failed.append("negative_phrasing")
        }
        return failed
    }

    /// The cast against the clips: someone in no clip, and a clip whose
    /// prompt names someone it does not show (their looks would be missing).
    public static func castWarnings(_ cast: [ClipCharacter], clips: [ClipSpec]) -> [String] {
        var failed: [String] = []
        if cast.contains(where: { member in !clips.contains { $0.cast.contains(member.id) } }) {
            failed.append("character_in_no_clip")
        }
        if !clips.allSatisfy({ unlisted(cast, in: $0).isEmpty }) { failed.append("character_named_not_listed") }
        return failed
    }

    /// The characters a clip's prompt names but does not show.
    public static func unlisted(_ cast: [ClipCharacter], in clip: ClipSpec) -> [ClipCharacter] {
        cast.filter { !clip.cast.contains($0.id) && names(clip.prompt, $0.name) }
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
        var messages = [LLMMessage(.system, template(for: project.writingMethod).systemText),
                        LLMMessage(.user, userText(project))]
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
            return Outcome(plan: plan, failedChecks: check(plan, story: project.story, targetSeconds: project.targetSeconds,
                                                             method: project.writingMethod),
                           rawReply: nil, error: nil, writer: record, seconds: Date().timeIntervalSince(began))
        case .failure(let failure):
            return Outcome(plan: nil, failedChecks: [failure.rawValue], rawReply: raw,
                           error: "プランの返事を読めませんでした（\(failure.rawValue)）。今のプランはそのままです。",
                           writer: record, seconds: Date().timeIntervalSince(began))
        }
    }
}
