import Foundation

/// Reading a writer's reply: one JSON object with exactly the template's
/// keys, each a string. A Markdown fence around it is taken off; anything
/// else around it is a format failure (local_write.parse).
public enum ReplyParser {
    public enum Failure: String, Error, Sendable {
        case notJSON = "not_json"
        case wrongKeys = "wrong_keys"
    }

    public static func parse(_ reply: String, keys: [String]) -> Result<[String: String], Failure> {
        var body = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        if let fenced = body.wholeMatch(of: /```(?:json)?\s*(?<inner>(?s:.*?))\s*```/) {
            body = String(fenced.inner)
        }
        guard let data = body.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) else {
            return .failure(.notJSON)
        }
        guard let dictionary = object as? [String: Any], Set(dictionary.keys) == Set(keys) else {
            return .failure(.wrongKeys)
        }
        var fields: [String: String] = [:]
        for key in keys {
            guard let value = dictionary[key] as? String else { return .failure(.wrongKeys) }
            fields[key] = value
        }
        return .success(fields)
    }
}

/// Text the user quoted: 「…」, “…” or "…". Each is a spoken line or text in
/// the picture, and must come back word for word (4.2).
public enum QuotedText {
    public static func spans(in text: String) -> [String] {
        var spans: [String] = []
        for match in text.matches(of: /「(?<a>[^」]+)」|“(?<b>[^”]+)”|"(?<c>[^"]+)"/) {
            if let a = match.a { spans.append(String(a)) }
            else if let b = match.b { spans.append(String(b)) }
            else if let c = match.c { spans.append(String(c)) }
        }
        return spans
    }

    /// The exact quoted text in single, curly or Japanese quotes becomes
    /// straight double quotes, the form H3's prompts use for visible text
    /// (A.12: the 4B writes '珈琲 月光'). Only the user's own spans are
    /// touched. Returns the text and whether anything changed.
    public static func normalizeQuotes(_ text: String, spans: [String]) -> (String, Bool) {
        var result = text
        for span in spans {
            for (left, right) in [("'", "'"), ("\u{2018}", "\u{2019}"), ("\u{201C}", "\u{201D}"), ("「", "」")] {
                result = result.replacingOccurrences(of: left + span + right, with: "\"" + span + "\"")
            }
        }
        return (result, result != text)
    }
}

/// The checks of a video prompt (enhance.check of tools/prompt_phase0, with
/// the same names), and the assembly of the four strings into the prompt
/// H3cApp reads (enhance.assemble).
public enum VideoChecks {
    static let shotPattern = /\[Shot (\d+)\]/
    static let cutPattern = /\[Shot (\d+)\]\s*At (\d{2}):(\d{2})\.(\d{3})\b/
    static let spokenPattern = /<d>((?s:.*?))<\/d>/
    static let languageTag = /\s*\[[A-Z][A-Za-z -]*\]/
    static let cjk = /[\u{3040}-\u{30FF}\u{3400}-\u{9FFF}\u{FF00}-\u{FFEF}]/
    static let quotedEnglish = /"[^"\n]*"/

    public static func spokenLines(in text: String) -> [String] {
        text.matches(of: spokenPattern).map { String($0.1) }
    }

    public static func containsKanji(_ text: String) -> Bool {
        text.unicodeScalars.contains { (0x3400...0x9FFF).contains($0.value) }
    }

    /// The fixed first line of each mode (2.1), which the app writes itself.
    public static func alignmentLine(mode: VideoMode, shots: Int, seconds: Double) -> String? {
        switch mode {
        case .t2va:
            return nil
        case .i2va:
            return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        case .fl2va:
            return "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot \(shots)) aligns with the \(String(format: "%.2f", seconds))-second mark of the target video."
        }
    }

    static func shotCount(_ description: String) -> Int {
        max(1, description.matches(of: shotPattern).count)
    }

    /// A small writer sometimes writes the alignment line itself (A.8): the
    /// exact fixed line at the start of the description is taken off.
    public static func cleaned(_ fields: VideoFields, mode: VideoMode, seconds: Int) -> VideoFields {
        var result = fields
        let description = fields.description.trimmingCharacters(in: .whitespacesAndNewlines)
        if let line = alignmentLine(mode: mode, shots: shotCount(description), seconds: Double(seconds)),
           description.hasPrefix(line) {
            result.description = String(description.dropFirst(line.count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return result
    }

    public static func assemble(_ fields: VideoFields, mode: VideoMode, seconds: Int) -> String {
        let description = fields.description.trimmingCharacters(in: .whitespacesAndNewlines)
        var parts: [String] = []
        if let line = alignmentLine(mode: mode, shots: shotCount(description), seconds: Double(seconds)) {
            parts.append(line)
        }
        parts.append("integrated_multimodal_description: " + description)
        parts.append("overall_soundscape: " + fields.soundscape.trimmingCharacters(in: .whitespacesAndNewlines))
        parts.append("non_diegetic_music: " + fields.music.trimmingCharacters(in: .whitespacesAndNewlines))
        return parts.joined(separator: "\n\n")
    }

    /// re.split(r"(?<=[.!?])\s+", text.strip()): a new sentence starts
    /// after whitespace that follows ".", "!" or "?".
    static func sentences(_ text: String) -> Int {
        let trimmed = Array(text.trimmingCharacters(in: .whitespacesAndNewlines))
        guard !trimmed.isEmpty else { return 0 }
        var count = 1
        var index = 1
        while index < trimmed.count {
            if trimmed[index].isWhitespace && ".!?".contains(trimmed[index - 1]) {
                while index < trimmed.count && trimmed[index].isWhitespace { index += 1 }
                if index < trimmed.count { count += 1 }
                continue
            }
            index += 1
        }
        return count
    }

    /// The names of the checks that fail, in enhance.check's order, then the
    /// app's own. dialogue and screenText are the lines a test case names;
    /// quoted is what the app found quoted in the user's text without
    /// knowing which is which.
    public static func check(_ fields: VideoFields, mode: VideoMode, level: EnhanceLevel,
                             seconds: Int, dialogue: [String] = [], screenText: [String] = [],
                             quoted: [String] = []) -> [String] {
        var failed: [String] = []
        let description = fields.description.trimmingCharacters(in: .whitespacesAndNewlines)
        let numbers = description.matches(of: shotPattern).compactMap { Int($0.1) }
        if !description.hasPrefix("[Shot 1]") { failed.append("starts_with_shot_1") }
        if numbers != Array(stride(from: 1, through: numbers.count, by: 1)) {
            failed.append("shot_numbers")
        }
        let cuts: [(Int, Double)] = description.matches(of: cutPattern).compactMap { match in
            guard let shot = Int(match.1), let minutes = Int(match.2), let secs = Int(match.3),
                  let millis = Int(match.4) else { return nil }
            return (shot, Double(minutes * 60 + secs) + Double(millis) / 1000.0)
        }
        let expectedCuts = numbers.count >= 2 ? Array(2...numbers.count) : []
        if cuts.map({ $0.0 }) != expectedCuts { failed.append("cut_time_missing") }
        let times = cuts.map { $0.1 }
        if zip(times, times.dropFirst()).contains(where: { $1 <= $0 }) {
            failed.append("cut_times_not_increasing")
        }
        if times.contains(where: { $0 <= 0 || $0 >= Double(seconds) }) {
            failed.append("cut_time_outside_clip")
        }
        let spoken = spokenLines(in: description)
        if dialogue.contains(where: { line in !spoken.contains { $0.contains(line) } }) {
            failed.append("dialogue_not_verbatim")
        }
        if spoken.contains(where: { $0.prefixMatch(of: languageTag) == nil }) {
            failed.append("dialogue_language_tag")
        }
        if screenText.contains(where: { !description.contains("\"\($0)\"") }) {
            failed.append("screen_text_not_verbatim")
        }
        let all = [fields.description, fields.soundscape, fields.music]
        let labels = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"]
        if all.contains(where: { text in labels.contains { text.contains($0 + ":") } }) {
            failed.append("field_label_inside")
        }
        let joined = all.joined(separator: " ")
        let prose = joined.replacing(spokenPattern, with: "").replacing(quotedEnglish, with: "")
        if prose.firstMatch(of: cjk) != nil { failed.append("not_english_outside_quotes") }
        let soundscape = fields.soundscape.trimmingCharacters(in: .whitespacesAndNewlines)
        if soundscape.isEmpty { failed.append("soundscape_empty") }
        else if sentences(soundscape) > 4 { failed.append("soundscape_over_4_sentences") }
        let music = fields.music.trimmingCharacters(in: .whitespacesAndNewlines)
        if music.isEmpty { failed.append("music_empty") }
        else if music != "N/A" && sentences(music) > 3 { failed.append("music_over_3_sentences") }
        if level == .minimal && numbers.count > 1 { failed.append("minimal_has_cuts") }
        if mode == .fl2va && numbers.count > 1 { failed.append("fl2va_has_cuts") }
        if fields.summaryJa.firstMatch(of: cjk) == nil { failed.append("summary_not_japanese") }
        // The app's own (A.8): quoted text kept, no dialogue nobody asked for.
        let quotedOut = description.matches(of: quotedEnglish).map { String($0.0.dropFirst().dropLast()) }
        if quoted.contains(where: { span in
            !spoken.contains { $0.contains(span) } && !quotedOut.contains { $0.contains(span) } }) {
            failed.append("quoted_text_not_verbatim")
        }
        let asked = dialogue + quoted
        if spoken.contains(where: { line in !asked.contains { line.contains($0) } }) {
            failed.append("dialogue_added")
        }
        return failed
    }
}

/// The concise style's own warnings (after Ryko's notes): words about what
/// should not happen, which the model cannot follow, and shots longer than
/// the style asks. Spoken lines and quoted text are not looked at.
public enum RykoChecks {
    static let negative = /(?i)\b(no|not|never|without|don't|doesn't|isn't|aren't|won't|cannot|can't|nobody|nothing|neither|nor)\b/
    /// About three sentences of plain description; a provisional limit.
    public static let wordsPerShot = 70

    static func prose(_ text: String) -> String {
        text.replacing(VideoChecks.spokenPattern, with: "").replacing(VideoChecks.quotedEnglish, with: "")
    }

    public static func negativePhrasing(_ texts: [String]) -> Bool {
        texts.contains { prose($0).firstMatch(of: negative) != nil }
    }

    public static func video(_ fields: VideoFields) -> [String] {
        var failed: [String] = []
        if negativePhrasing([fields.description, fields.soundscape]) { failed.append("negative_phrasing") }
        let shots = VideoChecks.shotCount(fields.description)
        let words = prose(fields.description).replacing(VideoChecks.cutPattern, with: "")
            .replacing(VideoChecks.shotPattern, with: "").split(whereSeparator: \.isWhitespace).count
        if words > wordsPerShot * shots { failed.append("too_long_for_concise") }
        return failed
    }
}

/// The checks of an image prompt: quoted text kept, English prose, a known
/// aspect ratio, a Japanese summary.
public enum ImageChecks {
    public static let aspectRatios = ["1:1", "5:4", "4:3", "3:2", "16:9", "21:9", "4:5", "3:4", "2:3", "9:16"]

    public static func check(_ fields: ImageFields, quoted: [String]) -> [String] {
        var failed: [String] = []
        if fields.expandedCaption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            failed.append("caption_empty")
        }
        if !aspectRatios.contains(fields.aspectRatio.trimmingCharacters(in: .whitespaces)) {
            failed.append("aspect_ratio_unknown")
        }
        if quoted.contains(where: { !fields.expandedCaption.contains("\"\($0)\"") }) {
            failed.append("quoted_text_not_verbatim")
        }
        let prose = fields.expandedCaption.replacing(VideoChecks.quotedEnglish, with: "")
        if prose.firstMatch(of: VideoChecks.cjk) != nil { failed.append("not_english_outside_quotes") }
        if fields.summaryJa.firstMatch(of: VideoChecks.cjk) == nil { failed.append("summary_not_japanese") }
        return failed
    }
}

/// The checks of a translation: quoted text kept.
public enum TranslationChecks {
    public static func check(_ fields: TranslationFields, quoted: [String]) -> [String] {
        var failed: [String] = []
        if fields.english.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            failed.append("translation_empty")
        }
        if quoted.contains(where: { !fields.english.contains($0) }) {
            failed.append("quoted_text_not_verbatim")
        }
        let prose = fields.english.replacing(/「[^」]*」/, with: "").replacing(VideoChecks.quotedEnglish, with: "")
        if prose.firstMatch(of: VideoChecks.cjk) != nil { failed.append("not_english_outside_quotes") }
        return failed
    }
}
