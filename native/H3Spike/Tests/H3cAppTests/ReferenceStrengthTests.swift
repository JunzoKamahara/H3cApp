import XCTest
import H3Engine
@testable import H3cApp

/// A RefMod reference's "strength" in "reference_paths" (GitHub issue #19):
/// the documented range is above 0 and at most 1, and 1 itself is allowed.
/// A JSON 1 is an NSNumber that also casts to Bool, which once made the
/// parser refuse strength 1. The bodies are read by JSONSerialization, as the
/// API reads them.
final class ReferenceStrengthTests: XCTestCase {
    private let refmod = "/tmp/kit7_comfyui_refmod.safetensors"

    private func parse(_ json: String) throws -> Result<[H3ReferenceInput], ReferenceParseError> {
        let body = try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        return parseReferenceEntries(body?["reference_paths"])
    }

    func testStrengthUpToAndIncludingOneIsTaken() throws {
        for (text, expected) in [("1", Float(1)), ("1.0", 1), ("0.999", 0.999), ("0.5", 0.5), ("0.01", 0.01)] {
            let result = try parse(#"{"reference_paths": [{"path": "\#(refmod)", "strength": \#(text)}]}"#)
            switch result {
            case .success(let references):
                XCTAssertEqual(references.count, 1, text)
                XCTAssertEqual(references.first?.kind, .refmod, text)
                XCTAssertEqual(Double(references.first?.strength ?? -1), Double(expected), accuracy: 1e-6, text)
            case .failure(let error):
                XCTFail("strength \(text) was refused: \(error.message)")
            }
        }
    }

    func testStrengthOutsideTheRangeOrNotANumberIsRefused() throws {
        for text in ["0", "-0.5", "1.0001", "2", "true", "false", "\"1\""] {
            let result = try parse(#"{"reference_paths": [{"path": "\#(refmod)", "strength": \#(text)}]}"#)
            guard case .failure(let error) = result else {
                XCTFail("strength \(text) was taken")
                continue
            }
            XCTAssertTrue(error.message.contains("\"strength\" must be a number above 0 and at most 1"), "\(text): \(error.message)")
        }
    }
}
