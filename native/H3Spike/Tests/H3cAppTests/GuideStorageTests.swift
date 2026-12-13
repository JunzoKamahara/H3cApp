import XCTest
@testable import H3cApp

/// Spec 2C-2: places checked on their disk, space summed per disk.
final class GuideStorageTests: XCTestCase {
    /// Folders that exist, each on a disk; a free size per disk.
    struct Disks {
        var folders: [String: String] = [:]      // folder -> disk uuid
        var names: [String: String] = [:]        // uuid -> name
        var free: [String: Int64] = [:]          // uuid -> bytes
        var readOnly: Set<String> = []

        var probe: GuidePlaceProbe {
            GuidePlaceProbe(
                exists: { folders[$0] != nil },
                writable: { !readOnly.contains($0) },
                volume: { path in
                    let uuid = folders[path]
                    return (uuid, uuid.flatMap { names[$0] })
                },
                free: { path in folders[path].flatMap { free[$0] } })
        }
    }

    private let gib: Int64 = 1024 * 1024 * 1024

    private func standard() -> Disks {
        var disks = Disks()
        disks.folders = ["/": "INT", "/Users": "INT", "/Users/me": "INT", "/Volumes": "INT",
                         "/Volumes/Ext": "EXT", "/Volumes/Ext/Models": "EXT"]
        disks.names = ["INT": "Macintosh HD", "EXT": "Ext"]
        disks.free = ["INT": 100 * gib, "EXT": 50 * gib]
        return disks
    }

    func testAFolderNotMadeYetIsAskedThroughItsParent() {
        let probe = standard().probe
        XCTAssertEqual(GuidePlaceCheck.existingAncestor("/Volumes/Ext/Models/New/.downloads", probe: probe),
                       "/Volumes/Ext/Models")
        let checked = GuidePlaceCheck.check("/Users/me/Models/New", probe: probe)
        XCTAssertNil(checked.problem)
        XCTAssertEqual(checked.place?.volumeUUID, "INT")
    }

    func testADiskNotConnectedIsNotTheStartupDisk() {
        var disks = standard()
        disks.folders["/Volumes/Ext"] = nil
        disks.folders["/Volumes/Ext/Models"] = nil
        let checked = GuidePlaceCheck.check("/Volumes/Ext/Models/New", probe: disks.probe)
        XCTAssertEqual(checked.problem, .notConnected("Ext"))
        let space = GuideVolumeSpace.sum([GuideWrite(location: "/Volumes/Ext/Models/New", bytes: gib, kind: .download)],
                                         probe: disks.probe)
        XCTAssertEqual(space.count, 1)
        XCTAssertNil(space[0].free, "never the startup disk's space")
        XCTAssertFalse(space[0].fits)
    }

    func testAnotherDiskOfTheSameNameIsCaught() {
        let recorded = GuidePlaceCheck.check("/Volumes/Ext/Models/New", probe: standard().probe).place
        var disks = standard()
        disks.folders["/Volumes/Ext"] = "EXT2"
        disks.folders["/Volumes/Ext/Models"] = "EXT2"
        disks.names["EXT2"] = "Ext"
        disks.free["EXT2"] = 500 * gib
        let checked = GuidePlaceCheck.check("/Volumes/Ext/Models/New", recorded: recorded, probe: disks.probe)
        XCTAssertEqual(checked.problem, .otherDisk("Ext"))
        // Connected again: the same disk passes.
        XCTAssertNil(GuidePlaceCheck.check("/Volumes/Ext/Models/New", recorded: recorded, probe: standard().probe).problem)
    }

    func testAFolderThatCannotBeWritten() {
        var disks = standard()
        disks.readOnly = ["/Volumes/Ext/Models"]
        XCTAssertEqual(GuidePlaceCheck.check("/Volumes/Ext/Models/New", probe: disks.probe).problem,
                       .notWritable("/Volumes/Ext/Models"))
    }

    func testSpaceIsSummedPerDiskWithTheHeadroomOnce() {
        let probe = standard().probe
        let root = "/Volumes/Ext/Models/New"
        let space = GuideVolumeSpace.sum([
            GuideWrite(location: root + "/.downloads", bytes: 20 * gib, kind: .download),
            GuideWrite(location: root, bytes: 5 * gib, kind: .convert),
            GuideWrite(location: "/Users/me/cache/X", bytes: 18 * gib, kind: .cache),
        ], probe: probe)
        XCTAssertEqual(space.count, 2)
        let ext = space.first { $0.id == "EXT" }!
        XCTAssertEqual(ext.peak, 25 * gib)
        XCTAssertEqual(ext.requiredFree, 27 * gib)
        XCTAssertEqual(ext.locations, [root + "/.downloads", root])
        let internalDisk = space.first { $0.id == "INT" }!
        XCTAssertTrue(internalDisk.holdsCacheOnly)
        XCTAssertEqual(internalDisk.requiredFree, 20 * gib)
    }

    func testTheModelOnAnExternalDiskStillShowsTheInternalCacheShort() {
        var disks = standard()
        disks.free["INT"] = 10 * gib
        let space = GuideVolumeSpace.sum([
            GuideWrite(location: "/Volumes/Ext/Models/New", bytes: 20 * gib, kind: .download),
            GuideWrite(location: "/Users/me/cache/X", bytes: 18 * gib, kind: .cache),
        ], probe: disks.probe)
        XCTAssertTrue(space.first { $0.id == "EXT" }!.fits)
        let internalDisk = space.first { $0.id == "INT" }!
        XCTAssertFalse(internalDisk.fits)
        XCTAssertEqual(internalDisk.shortBy, 10 * gib)
    }

    func testExactlyEnoughFitsAndOneByteLessDoesNot() {
        var disks = standard()
        let writes = [GuideWrite(location: "/Users/me/New", bytes: 30 * gib, kind: .download)]
        disks.free["INT"] = 32 * gib
        XCTAssertTrue(GuideVolumeSpace.sum(writes, probe: disks.probe)[0].fits)
        disks.free["INT"] = 32 * gib - 1
        let short = GuideVolumeSpace.sum(writes, probe: disks.probe)[0]
        XCTAssertFalse(short.fits)
        XCTAssertEqual(short.shortBy, 1)
    }

    func testAPartFromAnotherDiskIsCopiedAndOnTheSameDiskCloned() {
        let probe = standard().probe
        XCTAssertNil(GuideWrite.copy(5 * gib, from: "/Users/me/Models/Old/FL2VA/video_vae", into: "/Users/me/Models/New", probe: probe))
        XCTAssertEqual(GuideWrite.copy(5 * gib, from: "/Users/me/Models/Old/FL2VA/video_vae",
                                       into: "/Volumes/Ext/Models/New", probe: probe),
                       GuideWrite(location: "/Volumes/Ext/Models/New", bytes: 5 * gib, kind: .copy))
    }
}
