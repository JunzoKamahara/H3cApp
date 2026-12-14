import XCTest
@testable import H3cApp

final class AppLanguageTests: XCTestCase {
    func testOnlyAnAppOverrideSelectsALanguage() throws {
        let domain = "AppLanguageTests." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
        defer { defaults.removePersistentDomain(forName: domain) }

        XCTAssertEqual(AppLanguage.current(in: defaults, domain: domain), .system)
        for language in [AppLanguage.simplifiedChinese, .japanese, .english] {
            language.save(in: defaults)
            XCTAssertEqual(defaults.stringArray(forKey: "AppleLanguages"), [language.rawValue])
            XCTAssertEqual(AppLanguage.current(in: defaults, domain: domain), language)
        }

        defaults.set(["zh-Hans-CN", "en-US"], forKey: "AppleLanguages")
        XCTAssertEqual(AppLanguage.current(in: defaults, domain: domain), .simplifiedChinese)
        defaults.set(["fr-FR", "ja-JP"], forKey: "AppleLanguages")
        XCTAssertEqual(AppLanguage.current(in: defaults, domain: domain), .japanese)
        defaults.set(["fr-FR"], forKey: "AppleLanguages")
        XCTAssertEqual(AppLanguage.current(in: defaults, domain: domain), .english)

        AppLanguage.system.save(in: defaults)
        XCTAssertNil(defaults.persistentDomain(forName: domain)?["AppleLanguages"])
        XCTAssertEqual(AppLanguage.current(in: defaults, domain: domain), .system)
    }
}
