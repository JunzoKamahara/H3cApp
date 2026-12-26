import Foundation
import XCTest
import H3Engine
@testable import H3cApp

/// A generation with external conditioning that regenerates from latents
/// (GitHub issue #19, P2-4): the "latent" part, "denoise", the duplicate
/// check, what is refused before a job exists, the record, and the file the
/// engine reads.
@MainActor
final class RegenerateFromLatentsTests: XCTestCase {
    private let boundary = "h3-regenerate-test"

    private func spec(_ json: [String: Any]) -> Result<ExternalVideoSpec, HTTPRefusal> {
        ExternalVideoSpec.parse(json)
    }

    private func code(_ response: HTTPResponse) -> String? {
        ((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any])?["code"] as? String
    }

    private func code(_ json: [String: Any]) -> String? {
        guard case .failure(let refusal) = spec(json) else { return nil }
        return code(refusal.response)
    }

    private func rows() throws -> ExternalTextRows {
        try ExternalTextRows.parse(ExternalConditioningTests.safetensors()).get()
    }

    private func latents(value: Float = 0.25) throws -> H3Latents {
        try H3Latents.parse(LatentAPITests.latentFile(value: value)).get()
    }

    private func body(_ parts: [(name: String, type: String, data: Data)]) -> Data {
        var body = Data()
        for (index, part) in parts.enumerated() {
            let head = (index == 0 ? "" : "\r\n") + "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(part.name)\"\r\n"
                + "Content-Type: \(part.type)\r\n\r\n"
            body.append(Data(head.utf8))
            body.append(part.data)
        }
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return body
    }

    private func submission(_ params: [String: Any], latent: Data? = LatentAPITests.latentFile())
        -> Result<ExternalGenerateSubmission, HTTPRefusal> {
        var parts: [(name: String, type: String, data: Data)] = [
            ("params", "application/json", try! JSONSerialization.data(withJSONObject: params)),
            ("positive_conditioning", "application/x-safetensors", ExternalConditioningTests.safetensors()),
        ]
        if let latent { parts.append(("latent", "application/x-safetensors", latent)) }
        return ExternalGenerateEndpoint.check(body(parts), boundary: boundary, limits: ExternalConditioningLimits())
    }

    func testDenoiseIsANumberAboveZeroUpToOne() throws {
        XCTAssertNil(try spec([:]).get().denoise)
        XCTAssertEqual(try spec(["denoise": 0.6]).get().denoise, 0.6)
        XCTAssertEqual(try spec(["denoise": 1]).get().denoise, 1)
        for bad: Any in [0, -0.1, 1.01, true, "0.5", [0.5]] {
            XCTAssertEqual(code(["denoise": bad]), "invalid_params", "\(bad)")
        }
        let given = try spec(["seconds": 3, "size_profile": "square"]).get()
        XCTAssertTrue(given.secondsGiven && given.sizeGiven)
        let none = try spec([:]).get()
        XCTAssertFalse(none.secondsGiven || none.sizeGiven)
    }

    /// The body takes an optional "latent" part, read by the engine's reader.
    func testTheGenerateBodyTakesAnOptionalLatentPart() throws {
        let with = try submission(["denoise": 0.6]).get()
        XCTAssertEqual(with.latents?.sha256, try latents().sha256)
        XCTAssertEqual(with.latents?.frames, 22)
        XCTAssertNil(try submission([:], latent: nil).get().latents)
        guard case .failure(let refusal) = submission([:], latent: LatentAPITests.latentFile(metadata: ["frames": "23"])) else {
            return XCTFail("latents that do not describe H3 latents should be refused")
        }
        XCTAssertEqual(refusal.response.status, 400)
        XCTAssertEqual(code(refusal.response), "invalid_latents")
        XCTAssertGreaterThan(ExternalConditioningLimits().maxBodyBytes,
                             ExternalConditioningLimits().maxConditioningBytes + ExternalConditioningLimits().maxLatentBytes)
    }

    /// Without latents the hash is what it was; the latents and denoise
    /// change it, and denoise 1 is the same as none given.
    func testTheLatentsAndDenoiseArePartOfTheDuplicateCheck() throws {
        let conditioning = try rows()
        let plain = try spec([:]).get()
        let before = plain.requestHash(conditioning: conditioning)
        XCTAssertEqual(plain.requestHash(conditioning: conditioning, initial: nil), before)
        let initial = try latents()
        let from = plain.requestHash(conditioning: conditioning, initial: initial)
        XCTAssertNotEqual(from, before)
        XCTAssertEqual(try spec(["denoise": 1]).get().requestHash(conditioning: conditioning, initial: initial), from)
        let partly = try spec(["denoise": 0.6]).get().requestHash(conditioning: conditioning, initial: initial)
        XCTAssertNotEqual(partly, from)
        XCTAssertNotEqual(try spec(["denoise": 0.6]).get().requestHash(conditioning: conditioning,
                                                                       initial: try latents(value: 0.5)), partly)
    }

    /// Refused before a job exists: the size or length given with latents,
    /// denoise without them. Latents alone go on to the app's state.
    func testWhatRegeneratingFromLatentsRefuses() throws {
        let model = GenerationViewModel()
        let jobs = model.apiJobs.jobs.count
        func submit(_ params: [String: Any], latent: Data? = LatentAPITests.latentFile()) throws -> HTTPResponse {
            model.submitExternalGenerate(try submission(params, latent: latent).get())
        }
        let seconds = try submit(["seconds": 5])
        XCTAssertEqual(seconds.status, 400)
        XCTAssertEqual(code(seconds), "unsupported_param")
        XCTAssertEqual(code(try submit(["size_profile": "square"])), "unsupported_param")
        let alone = try submit(["denoise": 0.6], latent: nil)
        XCTAssertEqual(alone.status, 400)
        XCTAssertEqual(code(alone), "invalid_params")
        XCTAssertEqual(code(try submit(["denoise": 0.6])), "engine_not_ready")
        XCTAssertEqual(model.apiJobs.jobs.count, jobs)
    }

    /// A record and a job say what the latents were and the denoise, never
    /// the values; older records without them still read.
    func testTheRecordKeepsTheLatentsDigestAndDenoise() throws {
        let initial = try latents()
        let record = ExternalConditioningRecord(try rows(), initial: initial, denoise: 0.6)
        XCTAssertEqual(record.initialLatents?.sha256, initial.sha256)
        XCTAssertEqual(record.denoise, 0.6)
        let json = record.json
        XCTAssertEqual((json["initial_latents"] as? [String: Any])?["sha256"] as? String, initial.sha256)
        XCTAssertEqual(json["denoise"] as? Double, 0.6)
        XCTAssertEqual(ExternalConditioningRecord(try rows(), initial: initial, denoise: nil).denoise, 1)
        let plain = ExternalConditioningRecord(try rows(), initial: nil, denoise: nil)
        XCTAssertNil(plain.initialLatents)
        XCTAssertNil(plain.json["initial_latents"])
        XCTAssertEqual(plain, ExternalConditioningRecord(try rows()))
        let decoded = try JSONDecoder().decode(ExternalConditioningRecord.self, from: JSONEncoder().encode(record))
        XCTAssertEqual(decoded, record)
        // A record written before P2-4.
        let old = try JSONEncoder().encode(ExternalConditioningRecord(try rows()))
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: old) as? [String: Any])
        object.removeValue(forKey: "initialLatents")
        object.removeValue(forKey: "denoise")
        let read = try JSONDecoder().decode(ExternalConditioningRecord.self,
                                            from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(read.initialLatents)
    }

    /// The file the engine reads: written, read back the same.
    func testTheLatentsAreWrittenAsTheEnginesLatentFile() throws {
        let initial = try latents()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("h3-initial-\(UUID().uuidString).h3lt")
        defer { try? FileManager.default.removeItem(at: url) }
        try initial.writeLatentFile(to: url.path).get()
        let back = try H3Latents.read(latentFile: url.path).get()
        XCTAssertEqual(back, initial)
        guard case .failure = initial.writeLatentFile(to: "/nonexistent-h3-folder/x.h3lt") else {
            return XCTFail("an unwritable path should be refused")
        }
    }

    func testCapabilitiesDescribeTheLatentPartAndDenoise() throws {
        let model = GenerationViewModel()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: model.capabilitiesResponse().body) as? [String: Any])
        let caps = try XCTUnwrap(body["external_conditioning"] as? [String: Any])
        let parts = try XCTUnwrap(caps["parts"] as? [String: [String: Any]])
        XCTAssertEqual(parts["latent"]?["required"] as? Bool, false)
        XCTAssertEqual(parts["latent"]?["max_bytes"] as? Int, LatentDecodeLimits.largestLatentFile)
        let denoise = try XCTUnwrap((caps["params"] as? [String: [String: Any]])?["denoise"])
        XCTAssertEqual(denoise["default"] as? Int, 1)
        XCTAssertEqual(denoise["refuses"] as? [String], ["seconds", "size_profile", "loras (pi-H3 adapters)"])
        XCTAssertEqual(denoise["all_zero_audio"] as? String, "silence")
    }
}
