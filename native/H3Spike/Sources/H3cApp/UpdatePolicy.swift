import Foundation

// How an offered app update is presented, apart from Sparkle so the tests
// can call it directly (docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md
// 6.1 and 6.3, docs/plans/SPARKLE_PHASE3_IMPLEMENTATION_TESTS.ja.md 2).

/// The level the update window shows. `unknown` is a signed feed whose
/// h3c fields cannot be read: shown as a plain update, but skipping it asks
/// again, as for a security update.
enum UpdateLevel: Equatable {
    case normal, important, security, unknown
}

struct UpdateNotice: Equatable {
    let level: UpdateLevel
    /// The feed's impact text for a security level. nil: the generic text.
    let securitySummary: String?

    /// Skipping asks a second time (only for these two levels).
    var confirmsSkip: Bool { level == .security || level == .unknown }

    static let unreadable = UpdateNotice(level: .unknown, securitySummary: nil)
}

enum UpdatePolicy {
    // Sparkle 2.10.1 keys an item's custom elements by the qualified name
    // as written in the feed, so the prefix is fixed to h3c (the release
    // check, tools/release/check_appcast.py, refuses any other). Of several
    // securitySummary elements Sparkle keeps the one whose xml:lang suits
    // the app's language, as a trimmed string.
    static let severityKey = "h3c:severity"
    static let fixedInBuildKey = "h3c:securityFixedInBuild"
    static let securitySummaryKey = "h3c:securitySummary"

    /// A build number as the feed writes it: digits only, no leading zero,
    /// at most UInt64.max - the same rule as check_appcast.py.
    static func buildNumber(_ text: String?) -> UInt64? {
        guard let text, !text.isEmpty,
              text.utf8.allSatisfy({ (UInt8(ascii: "0")...UInt8(ascii: "9")).contains($0) }),
              text == "0" || !text.hasPrefix("0") else { return nil }
        return UInt64(text)
    }

    /// The notice for a candidate the feed offers. nil when both builds are
    /// numbers and the candidate is not newer (nothing to offer). A build
    /// that is not a number, an unknown or missing severity, or a fix
    /// boundary that is not a number or is past the candidate gives
    /// `unreadable`. A boundary above the installed build makes it a
    /// security update whatever the item's own severity: the user has not
    /// had that fix yet.
    static func notice(installedBuild: String, candidateBuild: String,
                       properties: [AnyHashable: Any]) -> UpdateNotice? {
        guard let installed = buildNumber(installedBuild),
              let candidate = buildNumber(candidateBuild) else { return .unreadable }
        guard candidate > installed else { return nil }

        let severity = text(properties[severityKey])
        let level: UpdateLevel
        switch severity {
        case "normal": level = .normal
        case "important": level = .important
        case "security": level = .security
        default: return .unreadable
        }

        let summary = text(properties[securitySummaryKey])
        if let rawFixed = text(properties[fixedInBuildKey]) {
            guard let fixed = buildNumber(rawFixed), fixed <= candidate else { return .unreadable }
            if installed < fixed {
                return UpdateNotice(level: .security, securitySummary: summary)
            }
        }
        return UpdateNotice(level: level, securitySummary: level == .security ? summary : nil)
    }

    private static func text(_ value: Any?) -> String? {
        guard let string = value as? String else { return nil }
        let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

/// What the user chose for an offered update. `later` is Sparkle's
/// dismiss: the update is offered again at the next check.
enum UpdateChoice: Equatable {
    case install, later, skip
}

/// One offered update's decision. Replies exactly once; for a level that
/// confirms skipping, "skip" first asks again, and going back (or Esc)
/// returns to the offer without replying. Skipped builds are remembered by
/// Sparkle, not here.
final class UpdateDecision {
    enum Phase: Equatable {
        case offering, confirmingSkip, answered
    }

    let confirmsSkip: Bool
    private(set) var phase: Phase = .offering
    private var reply: ((UpdateChoice) -> Void)?

    init(confirmsSkip: Bool, reply: @escaping (UpdateChoice) -> Void) {
        self.confirmsSkip = confirmsSkip
        self.reply = reply
    }

    func install() {
        if phase == .offering { answer(.install) }
    }

    func later() {
        // Closing the second question's window is not a skip either.
        if phase != .answered { answer(.later) }
    }

    /// Returns whether the second question is now showing.
    @discardableResult
    func requestSkip() -> Bool {
        guard phase == .offering else { return phase == .confirmingSkip }
        if confirmsSkip {
            phase = .confirmingSkip
            return true
        }
        answer(.skip)
        return false
    }

    func confirmSkip() {
        if phase == .confirmingSkip { answer(.skip) }
    }

    func cancelSkip() {
        if phase == .confirmingSkip { phase = .offering }
    }

    /// Sparkle ended the session on its own: a reply now would be stale.
    func abandon() {
        reply = nil
        phase = .answered
    }

    private func answer(_ choice: UpdateChoice) {
        let reply = self.reply
        self.reply = nil
        phase = .answered
        reply?(choice)
    }
}

/// How a failed update is told: by the phase Sparkle failed in (its error
/// codes, SUErrors.h of Sparkle 2.10.1), not by its wording. Sparkle has no
/// Japanese for a feed that fails its signature check, and calls a
/// downloaded update that fails its own check a failure to check.
struct UpdateFailure: Equatable {
    enum Phase: Equatable { case check, download, install }
    let phase: Phase
    /// Our own explanation; nil keeps Sparkle's.
    let text: String?

    static let sparkleDomain = "SUSparkleErrorDomain"

    /// Sparkle's own words for an error: its description, then what to do
    /// when it says (running from a disk image, 1003, or from where it was
    /// downloaded, 1005: move H3cApp to the Applications folder).
    static func sparkleText(_ error: Error) -> String {
        let error = error as NSError
        let description = error.localizedDescription
        guard let suggestion = error.localizedRecoverySuggestion, !suggestion.isEmpty,
              !description.contains(suggestion) else { return description }
        return description + "\n" + suggestion
    }

    /// - feedSignatureText: Sparkle's own description of a feed that failed
    ///   its signature check, in the language Sparkle used (it reports that
    ///   failure with the same code as an unreadable feed).
    /// - downloading: the update itself was being downloaded. Sparkle's
    ///   SUDownloadError (2001) also stands for a feed that could not be
    ///   fetched (SUAppcastDriver) and for release notes, so the code alone
    ///   does not say which step failed.
    static func of(_ error: Error, feedSignatureText: String?, downloading: Bool = false) -> UpdateFailure {
        let error = error as NSError
        guard error.domain == sparkleDomain else { return UpdateFailure(phase: .check, text: nil) }
        switch error.code {
        case 2000..<3000:
            return UpdateFailure(phase: downloading ? .download : .check, text: nil)
        case 3000..<5000:
            // SUSignatureError 3001, SUValidationError 3002, anywhere in the
            // chain (an installer error wraps them).
            var next: NSError? = error
            while let current = next {
                if current.domain == sparkleDomain && (current.code == 3001 || current.code == 3002) {
                    return UpdateFailure(phase: .install, text: String(localized: "ダウンロードした更新の署名を確かめられなかったため、インストールしていません。いまのH3cAppはそのまま使えます。時間をおいてから、もう一度お試しください。"))
                }
                next = current.userInfo[NSUnderlyingErrorKey] as? NSError
            }
            return UpdateFailure(phase: .install, text: nil)
        case 1000 where feedSignatureText != nil && error.localizedDescription == feedSignatureText:
            return UpdateFailure(phase: .check, text: String(localized: "更新情報の署名を確かめられなかったため、更新を案内していません。いまのH3cAppはそのまま使えます。時間をおいてから、もう一度確かめてください。"))
        default:
            return UpdateFailure(phase: .check, text: nil)
        }
    }
}
