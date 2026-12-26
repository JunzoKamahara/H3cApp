import XCTest
import H3Engine
@testable import H3cApp

/// A RefMod's "strength" in "reference_paths": above 0 and at most 1. A JSON
/// 1 or 1.0 was refused (taken for a Boolean); found with CoZooo's ComfyUI
/// node, which sends 1.0 by default (GitHub issue #19).
final class ReferenceStrengthTests: XCTestCase {
    private func parse(_ strength: String) -> Result<[H3ReferenceInput], ReferenceParseError> {
        let json = #"[{"path": "/tmp/kit.safetensors", "strength": "# + strength + "}]"
        let value = try! JSONSerialization.jsonObject(with: Data(json.utf8))
        return parseReferenceEntries(value)
    }

    func testStrengthsAboveZeroUpToOneAreTaken() throws {
        for (text, expected) in [("1", Float(1)), ("1.0", 1), ("0.999", 0.999), ("0.5", 0.5), ("0.01", 0.01)] {
            switch parse(text) {
            case .success(let references):
                XCTAssertEqual(references.count, 1, text)
                XCTAssertEqual(references.first?.strength ?? -1, expected, accuracy: 1e-6, text)
            case .failure(let error):
                XCTFail("\(text): \(error.message)")
            }
        }
    }

    func testOtherStrengthsAreRefused() {
        for text in ["0", "-0.5", "1.0001", "2", "true", "false", #""1""#] {
            guard case .failure(let error) = parse(text) else {
                XCTFail("\(text) was taken"); continue
            }
            XCTAssertTrue(error.message.contains("\"strength\" must be a number above 0 and at most 1"), "\(text): \(error.message)")
        }
    }

    func testNullStrengthLeavesTheDefault() throws {
        guard case .success(let references) = parse("null") else { return XCTFail("null was refused") }
        XCTAssertEqual(references.count, 1)
        XCTAssertEqual(references.first?.strength, 1)
    }
}
