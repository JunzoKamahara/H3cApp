// docs/plans/QWEN35_ENCODER_PLAN.ja.md, §4.4 option B: the spoken lines of a
// prompt (inside <d>[Japanese] ...</d>) opened into hiragana with the
// operating system's own analysis (CFStringTokenizer's Latin transcription,
// then CFStringTransform Latin -> Hiragana), for a text encoder that
// misreads kanji. Kana, punctuation and other scripts stay as written.
//
//   swiftc -O kana.swift -o kana
//   kana "<line>" ...          one line each, opened
//   kana --check <tsv>          lines "written<TAB>expected", the share right
import Foundation

func hiragana(_ text: String) -> String {
    var out = ""
    let string = text as CFString
    let range = CFRangeMake(0, CFStringGetLength(string))
    let tokenizer = CFStringTokenizerCreate(nil, string, range, kCFStringTokenizerUnitWordBoundary,
                                            CFLocaleCreate(nil, CFLocaleIdentifier("ja" as CFString)))
    var last = 0
    while true {
        let type = CFStringTokenizerAdvanceToNextToken(tokenizer)
        if type.isEmpty { break }
        let token = CFStringTokenizerGetCurrentTokenRange(tokenizer)
        let start = String.Index(utf16Offset: token.location, in: text)
        if token.location > last {   // what the tokenizer stepped over (spaces, punctuation)
            out += String(text[String.Index(utf16Offset: last, in: text)..<start])
        }
        let end = String.Index(utf16Offset: token.location + token.length, in: text)
        let word = String(text[start..<end])
        if word.unicodeScalars.contains(where: { (0x4E00...0x9FFF).contains($0.value) || (0x3400...0x4DBF).contains($0.value) || $0.value == 0x3005 }),
           let latin = CFStringTokenizerCopyCurrentTokenAttribute(tokenizer, kCFStringTokenizerAttributeLatinTranscription) as? String {
            let mutable = NSMutableString(string: latin)
            CFStringTransform(mutable, nil, kCFStringTransformLatinHiragana, false)
            out += mutable as String
        } else {
            out += word
        }
        last = token.location + token.length
    }
    let length = (text as NSString).length
    if last < length { out += String(text[String.Index(utf16Offset: last, in: text)...]) }
    return out
}

let arguments = Array(CommandLine.arguments.dropFirst())
if arguments.first == "--check", arguments.count == 2 {
    let lines = try String(contentsOfFile: arguments[1], encoding: .utf8).split(separator: "\n")
    var right = 0
    for line in lines {
        let parts = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 2 else { continue }
        let got = hiragana(parts[0])
        let ok = got == parts[1]
        if ok { right += 1 }
        print("\(ok ? "ok  " : "DIFF") \(parts[0])\n     got      \(got)\n     expected \(parts[1])")
    }
    print("\(right) of \(lines.count) exactly as expected")
} else {
    for line in arguments { print(hiragana(line)) }
}
