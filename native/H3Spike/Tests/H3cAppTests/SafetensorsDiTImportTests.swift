import XCTest
import H3Engine
@testable import H3cApp

/// What the import screens make of single-file safetensors DiTs in the
/// shapes ComfyUI-side tools write: names under "model.diffusion_model.",
/// int8 records in "_quantization_metadata", some blocks left in BF16, a
/// BF16 AdaLN table; and a whole BF16 checkpoint in one file. The files are
/// tiny stand-ins with the tensor names and dtypes of the real ones.
final class SafetensorsDiTImportTests: XCTestCase {
    private struct Tensor {
        let name: String, dtype: String, shape: [Int]
        var bytes: Int { shape.reduce(1, *) * ["I8": 1, "U8": 1, "BF16": 2, "F16": 2, "F32": 4][dtype]! }
    }

    private func write(_ tensors: [Tensor], metadata: [String: String], to url: URL) throws {
        var header: [String: Any] = ["__metadata__": metadata]
        var offset = 0
        for t in tensors {
            header[t.name] = ["dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, offset + t.bytes]]
            offset += t.bytes
        }
        var json = try JSONSerialization.data(withJSONObject: header)
        while json.count % 8 != 0 { json.append(0x20) }
        var data = Data()
        var length = UInt64(json.count).littleEndian
        data.append(Data(bytes: &length, count: 8))
        data.append(json)
        // Scales 1.0 (F32), everything else zero.
        for t in tensors {
            if t.name.hasSuffix(".weight_scale") {
                for _ in 0 ..< t.shape.reduce(1, *) { data.append(contentsOf: [0, 0, 0x80, 0x3f]) }
            } else {
                data.append(Data(count: t.bytes))
            }
        }
        try data.write(to: url)
    }

    private func dit(prefix: String, int8Blocks: Set<Int>, blocks: Int = 3) -> [Tensor] {
        var list = [Tensor(name: prefix + "adaln_t_table", dtype: "BF16", shape: [3, 8]),
                    Tensor(name: prefix + "video_patch_proj.weight", dtype: "BF16", shape: [8, 4]),
                    Tensor(name: prefix + "audio_patch_proj.weight", dtype: "BF16", shape: [8, 4]),
                    Tensor(name: prefix + "final_layer.video_out.weight", dtype: "BF16", shape: [4, 8])]
        for block in 0 ..< blocks {
            for linear in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
                let name = prefix + "blocks.\(block).\(linear)"
                if int8Blocks.contains(block) {
                    list.append(Tensor(name: name + ".weight", dtype: "I8", shape: [384, 8]))
                    list.append(Tensor(name: name + ".weight_scale", dtype: "F32", shape: [384, 1]))
                } else {
                    list.append(Tensor(name: name + ".weight", dtype: "BF16", shape: [384, 8]))
                }
            }
        }
        return list
    }

    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("h3-safetensors-dit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    func testMixedInt8WithMetadataRecordsAndPrefix() throws {
        let prefix = "model.diffusion_model."
        var layers: [String] = []
        for block in [1, 2] {
            for linear in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
                layers.append("\"blocks.\(block).\(linear)\": {\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 4}")
            }
        }
        let records = "{\"format_version\": \"1.0\", \"layers\": {" + layers.joined(separator: ", ") + "}}"
        let url = folder.appendingPathComponent("merge_HQ.safetensors")
        try write(dit(prefix: prefix, int8Blocks: [1, 2]), metadata: ["_quantization_metadata": records], to: url)
        let pick = ImportPick(path: url.path)
        XCTAssertNil(pick.error)
        let info = try XCTUnwrap(pick.info)
        XCTAssertEqual(info.role, .dit)
        XCTAssertTrue(info.comfyInt8 && info.convRot && info.curveAdaLN)
        XCTAssertEqual(info.mainType, "INT8 ConvRot")
        XCTAssertEqual(info.ditBlocks, 3)
        XCTAssertEqual(info.int8Blocks, 2)
        let note = try XCTUnwrap(safetensorsDiTNote(info))
        XCTAssertTrue(note.contains("BF16"), note)
    }

    func testWholeBF16FileAndItsShard() throws {
        let whole = folder.appendingPathComponent("merge_bf16.safetensors")
        try write(dit(prefix: "", int8Blocks: []), metadata: [:], to: whole)
        let pick = ImportPick(path: whole.path)
        let info = try XCTUnwrap(pick.info, pick.error ?? "")
        XCTAssertFalse(info.comfyInt8)
        XCTAssertEqual(info.mainType, "BF16")
        XCTAssertNotNil(safetensorsDiTNote(info))
        // A shard of a split checkpoint (block 2's MLP is elsewhere) is
        // left out, as the official model folders' shards are.
        let shard = folder.appendingPathComponent("diffusion_pytorch_model-00001-of-00002.safetensors")
        try write(dit(prefix: "", int8Blocks: []).filter { !$0.name.hasPrefix("blocks.2.mlp") },
                  metadata: [:], to: shard)
        XCTAssertNil(ImportPick(path: shard.path).info)
    }

    func testInt8WithoutAnyRecordIsRefused() throws {
        let url = folder.appendingPathComponent("no_records.safetensors")
        try write(dit(prefix: "", int8Blocks: [0, 1, 2]), metadata: [:], to: url)
        let pick = ImportPick(path: url.path)
        XCTAssertNil(pick.info)
        XCTAssertTrue(pick.error?.contains("comfy_quant") ?? false, pick.error ?? "")
    }
}
