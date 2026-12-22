import XCTest
@testable import H3cApp

/// Two copies into one project's references folder at once
/// (ProjectFiles.importReference): two API requests naming the same upload,
/// or a retry with the same client_request_id, copy it before either starts
/// generating. Both get the one copy; a file of the same name and other
/// bytes gets the next free name, as it does one at a time.
final class ReferenceImportRaceTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = try UploadTestSupport.temporaryDirectory("h3-import-race")
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    private func file(_ name: String, in subfolder: String, bytes: Data) throws -> URL {
        let directory = folder.appendingPathComponent(subfolder, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(name)
        try bytes.write(to: url)
        return url
    }

    /// Runs `copies` at the same moment, `rounds` times, each round into a
    /// new project: the paths each got, or the errors.
    private func race(_ sources: [URL], rounds: Int) -> [[Result<String, Error>]] {
        (0..<rounds).map { round in
            let project = folder.appendingPathComponent("project-\(round)", isDirectory: true)
            try? FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            let lock = NSLock()
            var results = [Result<String, Error>?](repeating: nil, count: sources.count)
            let start = DispatchSemaphore(value: 0)
            let group = DispatchGroup()
            for (index, source) in sources.enumerated() {
                group.enter()
                Thread.detachNewThread {
                    start.wait()
                    let result = Result { try ProjectFiles.importReference(source.path, into: project, inside: source.deletingLastPathComponent()) }
                    lock.lock()
                    results[index] = result
                    lock.unlock()
                    group.leave()
                }
            }
            for _ in sources { start.signal() }
            group.wait()
            return results.map { $0! }
        }
    }

    func testTheSameFileCopiedAtOnceIsCopiedOnce() throws {
        let bytes = Data((0..<(4 << 20)).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        let source = try file("upload-x.png", in: "uploads", bytes: bytes)
        for (round, results) in race(Array(repeating: source, count: 6), rounds: 20).enumerated() {
            let paths = try results.map { try $0.get() }
            XCTAssertEqual(Set(paths).count, 1, "round \(round): \(paths)")
            let references = folder.appendingPathComponent("project-\(round)/references")
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: references.path), ["upload-x.png"], "round \(round)")
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: paths[0])), bytes)
        }
    }

    func testFilesOfTheSameNameCopiedAtOnceEachGetAName() throws {
        let one = try file("picture.png", in: "a", bytes: Data(repeating: 1, count: 2 << 20))
        let two = try file("picture.png", in: "b", bytes: Data(repeating: 2, count: 2 << 20))
        for (round, results) in race([one, two, one, two], rounds: 20).enumerated() {
            let paths = try results.map { try $0.get() }
            XCTAssertEqual(paths[0], paths[2], "round \(round)")
            XCTAssertEqual(paths[1], paths[3], "round \(round)")
            XCTAssertNotEqual(paths[0], paths[1], "round \(round)")
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: paths[0])), Data(repeating: 1, count: 2 << 20))
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: paths[1])), Data(repeating: 2, count: 2 << 20))
            let references = folder.appendingPathComponent("project-\(round)/references")
            XCTAssertEqual(Set(try FileManager.default.contentsOfDirectory(atPath: references.path)),
                           ["picture.png", "picture 2.png"], "round \(round)")
        }
    }
}
