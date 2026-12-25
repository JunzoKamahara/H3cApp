"""Tests of the ComfyUI node's client, without ComfyUI, torch or H3cApp:
python3 -I -m unittest discover -s tools/comfyui/tests -v"""
import importlib.util
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.join(os.path.dirname(HERE), "ComfyUI-H3cApp-Jobs")
spec = importlib.util.spec_from_file_location("h3capp_client", os.path.join(PACKAGE, "h3capp_client.py"))
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)

C1_ROWS = os.path.expanduser("~/H3cApp-models/issue19-run/out/rowsA.safetensors")
W = client.WIDTH


def cond(rows=3, fill=0.5, **extras):
    tensor = [[[fill + 0.001 * r] * W for r in range(rows)]]
    meta = {"pooled_output": None, "minimax_token_tags": [1] * rows}
    meta.update(extras)
    return [[tensor, meta]]


def read_safetensors(data):
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    return header, data[8 + n:]


def bf16_to_float(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


class ConditioningTests(unittest.TestCase):
    def test_plain_text_conditioning(self):
        bf16, rows = client.conditioning_rows(cond(3))
        self.assertEqual(rows, 3)
        self.assertEqual(len(bf16), 3 * W * 2)
        first = struct.unpack("<H", bf16[:2])[0]
        self.assertEqual(bf16_to_float(first), 0.5)

    def test_tags_may_be_nested_or_missing_mask(self):
        c = cond(2)
        c[0][1]["minimax_token_tags"] = [[1, 1]]
        c[0][1]["attention_mask"] = [[1, 1]]
        self.assertEqual(client.conditioning_rows(c)[1], 2)

    def test_refusals(self):
        cases = {
            "two entries": cond(2) + cond(2),
            "batch 2": [[[[[0.0] * W] * 2] * 2, {"minimax_token_tags": [1, 1]}]],
            "width": [[[[[0.0] * 4096] * 2], {"minimax_token_tags": [1, 1]}]],
            "picture rows": cond(3, minimax_token_tags=[1, 0, 1]),
            "masked rows": cond(3, attention_mask=[1, 1, 0]),
            "pooled": cond(2, pooled_output=[0.0]),
            "area": cond(2, area=(64, 64, 0, 0)),
            "time range": cond(2, start_percent=0.2),
            "wrong tag count": cond(3, minimax_token_tags=[1, 1]),
        }
        for name, value in cases.items():
            with self.subTest(name):
                with self.assertRaises(client.H3cAppError) as e:
                    client.conditioning_rows(value)
                self.assertEqual(e.exception.code, "invalid_conditioning")
        no_tags = cond(2)
        del no_tags[0][1]["minimax_token_tags"]
        with self.assertRaises(client.H3cAppError):
            client.conditioning_rows(no_tags)
        with self.assertRaises(client.H3cAppError):
            client.conditioning_rows(cond(3), max_rows=2)
        with self.assertRaises(client.H3cAppError):
            client.conditioning_rows(cond(1, fill=float("inf")))

    def test_bf16_rounds_to_nearest_even(self):
        # 1 + 2^-8 is halfway between two BF16 values: to the even one (1.0);
        # 1 + 3*2^-8 is halfway too: to the even one above.
        values = [1.0, 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -2.5, 1.0 + 2 ** -8 + 2 ** -20]
        bits = struct.unpack("<5H", client._bf16_bytes_from_floats(values))
        self.assertEqual(bits, (0x3F80, 0x3F80, 0x3F82, 0xC020, 0x3F81))


class FormatTests(unittest.TestCase):
    def test_pack_layout(self):
        bf16, rows = client.conditioning_rows(cond(4))
        data = client.pack_rows(bf16, rows)
        header, payload = read_safetensors(data)
        self.assertEqual(header["__metadata__"], {"format_version": "1", "modality": "text",
                                                  "source_profile": client.SOURCE_PROFILE,
                                                  "target_space": client.TARGET_SPACE})
        self.assertEqual(header["embedding"], {"dtype": "BF16", "shape": [4, W], "data_offsets": [0, 4 * W * 2]})
        self.assertEqual(header["tags"]["shape"], [4])
        self.assertEqual(payload, bf16 + b"\x01" * 4)
        self.assertEqual(struct.unpack("<Q", data[:8])[0] % 8, 0)

    @unittest.skipUnless(os.path.exists(C1_ROWS), "C1's rows are not on this Mac")
    def test_same_file_and_digest_as_c1(self):
        with open(C1_ROWS, "rb") as f:
            data = f.read()
        header, payload = read_safetensors(data)
        rows = header["embedding"]["shape"][0]
        bf16 = payload[:rows * W * 2]
        self.assertEqual(client.rows_digest(bf16, rows),
                         "27c9523d60be46f8838b854ac51d2662db85a5859bd6cfc8af2e36bcd83f302b")
        # Float32 values that are exactly these BF16 values come back unchanged.
        floats = [bf16_to_float(b) for b in struct.unpack(f"<{rows * W}H", bf16)]
        tensor = [[floats[r * W:(r + 1) * W] for r in range(rows)]]
        again, n = client.conditioning_rows([[tensor, {"pooled_output": None, "minimax_token_tags": [1] * rows}]])
        self.assertEqual((again, n), (bf16, rows))

    def test_multipart(self):
        body, content_type = client.multipart({"seconds": 2}, b"SAFE--TENSORS")
        boundary = content_type.split("boundary=")[1].encode()
        self.assertTrue(body.startswith(b"--" + boundary + b"\r\n"))
        self.assertTrue(body.endswith(b"--" + boundary + b"--\r\n"))
        self.assertIn(b'name="params"\r\nContent-Type: application/json\r\n\r\n{"seconds":2}\r\n', body)
        self.assertIn(b"Content-Type: application/octet-stream\r\n\r\nSAFE--TENSORS\r\n", body)


class FakeH3cApp(BaseHTTPRequestHandler):
    """GET /api/capabilities, POST /api/generate, GET /api/jobs/{id}, POST /api/cancel."""
    state = {}

    def log_message(self, *args):
        pass

    def answer(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.state
        if self.headers.get("Authorization"):
            s["authorization"] = self.headers.get("Authorization")
        if self.headers.get("Authorization") != "Bearer test-token":
            return self.answer(401, {"code": "unauthorized"})
        if self.path == "/api/capabilities":
            return self.answer(200, s["capabilities"])
        if self.path == "/api/jobs/J1/result":
            video = s.get("video", b"")
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Disposition", 'attachment; filename="../20261223-190231_seed1919.mp4"')
            self.send_header("Content-Length", str(s.get("claimed_length", len(video))))
            self.end_headers()
            self.wfile.write(video)
            return
        if self.path.startswith("/api/jobs/"):
            s["polls"] += 1
            state = s["final"] if s["polls"] >= 2 else "running"
            job = {"job_id": "J1", "state": state, "result": "/tmp/x.mp4" if state == "completed" else None,
                   "message": "the GPU ran out" if state == "failed" else None}
            if state == "running":
                job["progress"] = {"fraction": 0.5, "stage": "ノイズ除去", "detail": "4 / 8 ステップ"}
            return self.answer(200, job)
        self.answer(404, {})

    def do_POST(self):
        s = self.state
        if self.headers.get("Authorization"):
            s["authorization"] = self.headers.get("Authorization")
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/api/cancel":
            s["cancelled"] = json.loads(body)["job_id"]
            return self.answer(200, {"ok": True})
        if s.get("refuse_host"):
            return self.answer(403, {"error": "this Host may not upload", "code": "host_not_allowed"})
        s["content_type"] = self.headers["Content-Type"]
        s["body"] = body
        self.answer(202, {"job_id": "J1", "state": "running", "external_conditioning": {"sha256": s["sha"]}})


def capabilities(**changes):
    caps = {"available": True,
            "format": {"metadata": {"format_version": ["1"], "target_space": [client.TARGET_SPACE],
                                    "source_profile": [client.SOURCE_PROFILE], "modality": ["text"]},
                       "rows": [1, 2048]},
            "parts": {"positive_conditioning": {"max_bytes": 21235720}},
            "params": {"kind": {"values": ["video"]}, "count": {"values": [1]},
                       "seconds": {"min": 1, "max": 15}, "steps": {"min": 2, "max": 40},
                       "size_profile": {"values": ["square-medium", "landscape-medium"]},
                       "seed": {"min": 0, "max": "18446744073709551615"}, "client_request_id": {}}}
    caps.update(changes)
    return {"api_version": 4, "external_conditioning": caps}


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeH3cApp)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        bf16, rows = client.conditioning_rows(cond(3))
        FakeH3cApp.state = {"capabilities": capabilities(), "polls": 0, "final": "completed",
                            "sha": client.rows_digest(bf16, rows)}

    def run_node(self, **kw):
        args = dict(seconds=2, size_profile="landscape-medium", steps=8, seed=1919, base_url=self.url,
                    token="test-token", log=lambda *_: None)
        args.update(kw)
        with unittest.mock.patch.object(client.time, "sleep", lambda _: None):
            return client.run(cond(3), **args)

    def test_sends_once_and_returns_the_video(self):
        path, job = self.run_node()
        self.assertEqual((path, job["job_id"]), ("/tmp/x.mp4", "J1"))
        s = FakeH3cApp.state
        self.assertTrue(s["content_type"].startswith("multipart/form-data; boundary="))
        params = json.loads(s["body"].split(b"application/json\r\n\r\n")[1].split(b"\r\n")[0])
        self.assertEqual(params, {"kind": "video", "seconds": 2, "size_profile": "landscape-medium",
                                  "steps": 8, "seed": 1919})
        safetensors = s["body"].split(b"application/octet-stream\r\n\r\n")[1]
        header, _ = read_safetensors(safetensors)
        self.assertEqual(header["embedding"]["shape"], [3, W])

    def test_sent_rows_are_kept_only_when_asked(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            with unittest.mock.patch.dict(os.environ, {"H3CAPP_SAVE_CONDITIONING": ""}):
                self.run_node()
            self.assertEqual(os.listdir(folder), [])
            with unittest.mock.patch.dict(os.environ, {"H3CAPP_SAVE_CONDITIONING": folder}):
                self.run_node()
            sha = FakeH3cApp.state["sha"]
            self.assertEqual(os.listdir(folder), [sha + ".safetensors"])
            with open(os.path.join(folder, sha + ".safetensors"), "rb") as f:
                kept = f.read()
            self.assertEqual(kept, FakeH3cApp.state["body"].split(b"application/octet-stream\r\n\r\n")[1]
                             .rsplit(b"\r\n--", 1)[0])

    def test_a_pi_h3_adapter_goes_in_loras(self):
        FakeH3cApp.state["capabilities"] = capabilities(
            loras={"pi_h3_only": True, "max": 1},
            params=dict(capabilities()["external_conditioning"]["params"],
                        loras={"adapters": ["pi_h3_2step_dwd_adapter"], "max_items": 1}))
        self.run_node(steps=2, pi_h3_adapter=" pi_h3_2step_dwd_adapter ")
        params = json.loads(FakeH3cApp.state["body"].split(b"application/json\r\n\r\n")[1].split(b"\r\n")[0])
        self.assertEqual(params["loras"], ["pi_h3_2step_dwd_adapter"])
        self.assertEqual(params["steps"], 2)
        FakeH3cApp.state.pop("body")
        with self.assertRaises(client.H3cAppError) as caught:
            self.run_node(steps=2, pi_h3_adapter="dmad_minimax_h3_4step_full_critic.safetensors")
        self.assertEqual(caught.exception.code, "unknown_lora")
        self.assertNotIn("body", FakeH3cApp.state)

    def test_an_older_h3capp_takes_no_adapter(self):
        with self.assertRaises(client.H3cAppError) as caught:
            self.run_node(steps=2, pi_h3_adapter="pi_h3_2step_dwd_adapter")
        self.assertEqual(caught.exception.code, "unsupported_version")
        self.assertNotIn("body", FakeH3cApp.state)

    def test_no_adapter_sends_no_loras(self):
        self.run_node()
        self.assertNotIn(b'"loras"', FakeH3cApp.state["body"])

    def test_large_seed_goes_as_a_string(self):
        self.run_node(seed=2 ** 60)
        self.assertIn(b'"seed":"1152921504606846976"', FakeH3cApp.state["body"])

    def test_refused_before_sending(self):
        cases = {
            "no field": ({"api_version": 4}, "unsupported_version"),
            "other format": (capabilities(format={"metadata": {"format_version": ["2"]}}), "unsupported_version"),
            "other model": (capabilities(available=False), "unsupported_model"),
            "too many rows": (capabilities(format={"metadata": capabilities()["external_conditioning"]["format"]
                                                   ["metadata"], "rows": [1, 2]}), "invalid_conditioning"),
        }
        for name, (caps, code) in cases.items():
            with self.subTest(name):
                FakeH3cApp.state["capabilities"] = caps
                FakeH3cApp.state.pop("body", None)
                with self.assertRaises(client.H3cAppError) as e:
                    self.run_node()
                self.assertEqual(e.exception.code, code)
                self.assertNotIn("body", FakeH3cApp.state)
        FakeH3cApp.state["capabilities"] = capabilities()
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node(seconds=30)
        self.assertEqual(e.exception.code, "invalid_params")

    def test_failed_job(self):
        FakeH3cApp.state["final"] = "failed"
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node()
        self.assertEqual(e.exception.code, "failed")
        self.assertIn("the GPU ran out", str(e.exception))

    def test_digest_mismatch_cancels(self):
        FakeH3cApp.state["sha"] = "0" * 64
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node()
        self.assertEqual(e.exception.code, "digest_mismatch")
        self.assertEqual(FakeH3cApp.state.get("cancelled"), "J1")

    def test_interrupt_cancels_the_job(self):
        class Stop(Exception):
            pass

        def interrupted():
            if FakeH3cApp.state["polls"] >= 1:
                raise Stop()
        with self.assertRaises(Stop):
            self.run_node(interrupted=interrupted)
        self.assertEqual(FakeH3cApp.state.get("cancelled"), "J1")

    def test_wrong_token(self):
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node(token="other")
        self.assertEqual(e.exception.status, 401)

    def test_unreachable(self):
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node(base_url="http://127.0.0.1:9")
        self.assertEqual(e.exception.code, "unreachable")
        # ComfyUI's window takes these words for a network error of its own.
        for words in ("Connection refused", "urlopen", "Errno"):
            self.assertNotIn(words, str(e.exception))

    def test_is_local(self):
        for url in ("http://127.0.0.1:8420", "http://localhost:8420", "http://[::1]:8420"):
            self.assertTrue(client.is_local(url), url)
        for url in ("http://mac-studio.local:8420", "http://192.168.1.5:8420"):
            self.assertFalse(client.is_local(url), url)

    def download_folder(self):
        import tempfile
        folder = tempfile.mkdtemp(prefix="h3capp-download-")
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, ignore_errors=True))
        return folder

    def test_copy_video_downloads_the_result(self):
        FakeH3cApp.state["capabilities"] = capabilities(result={"file": "GET /api/jobs/{job_id}/result"})
        FakeH3cApp.state["video"] = bytes(range(256)) * 9000
        folder = self.download_folder()
        path, job = self.run_node(copy_video="yes", output_dir=folder)
        # The name H3cApp gave, as a plain name inside the folder.
        self.assertEqual(path, os.path.join(folder, "20261223-190231_seed1919.mp4"))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), FakeH3cApp.state["video"])
        self.assertEqual(job["downloaded_to"], path)
        # A second one does not replace the first.
        FakeH3cApp.state["polls"] = 0
        again, _ = self.run_node(copy_video="yes", output_dir=folder)
        self.assertEqual(again, os.path.join(folder, "20261223-190231_seed1919_1.mp4"))
        self.assertEqual(sorted(os.listdir(folder)), ["20261223-190231_seed1919.mp4", "20261223-190231_seed1919_1.mp4"])

    def test_copy_video_auto_on_this_machine_gives_the_path(self):
        FakeH3cApp.state["capabilities"] = capabilities(result={"file": "GET /api/jobs/{job_id}/result"})
        folder = self.download_folder()
        path, job = self.run_node(copy_video="auto", output_dir=folder)
        self.assertEqual(path, "/tmp/x.mp4")
        self.assertNotIn("downloaded_to", job)
        self.assertEqual(os.listdir(folder), [])

    def test_a_cut_short_download_leaves_nothing(self):
        FakeH3cApp.state["capabilities"] = capabilities(result={"file": "GET /api/jobs/{job_id}/result"})
        FakeH3cApp.state["video"] = b"x" * 1000
        FakeH3cApp.state["claimed_length"] = 2000
        folder = self.download_folder()
        with self.assertRaises(client.H3cAppError):
            self.run_node(copy_video="yes", output_dir=folder)
        self.assertEqual(os.listdir(folder), [])

    def test_an_h3capp_that_cannot_send_the_video(self):
        folder = self.download_folder()
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node(copy_video="yes", output_dir=folder)
        self.assertEqual(e.exception.code, "unsupported_version")
        self.assertIsNone(FakeH3cApp.state.get("content_type"))  # refused before sending

    def test_a_host_refusal_names_the_tunnel_port(self):
        FakeH3cApp.state["refuse_host"] = True
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node()
        self.assertEqual(e.exception.code, "host_not_allowed")
        self.assertIn("ssh -L 8420:127.0.0.1:8420", str(e.exception))

    def test_no_token_for_another_machine(self):
        missing = os.path.join(HERE, "no-such-token-file")
        with unittest.mock.patch.object(client, "TOKEN_FILE", missing), \
                unittest.mock.patch.dict(os.environ, {"H3CAPP_TOKEN": ""}), \
                unittest.mock.patch.object(client, "is_local", lambda _url: False):
            with self.assertRaises(client.H3cAppError) as e:
                self.run_node(token="")
        self.assertEqual(e.exception.code, "no_token")
        self.assertIn("api_token or H3CAPP_TOKEN", str(e.exception))

    def test_the_token_file_goes_only_to_this_mac(self):
        # H3cApp runs on this Mac (its token file is there), and a workflow
        # names another machine with api_token empty: the file is not read
        # and nothing is sent there with this Mac's token.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "api-token")
            with open(path, "w", encoding="utf-8") as f:
                f.write("this-macs-token\n")
            with unittest.mock.patch.object(client, "TOKEN_FILE", path), \
                    unittest.mock.patch.dict(os.environ, {"H3CAPP_TOKEN": ""}):
                self.assertEqual(client.read_token("", "http://127.0.0.1:8420"), "this-macs-token")
                self.assertEqual(client.read_token("", "http://localhost:8420"), "this-macs-token")
                for url in ("http://192.168.1.20:8420", "http://example.com:8420", "http://studio.local:8420"):
                    with self.assertRaises(client.H3cAppError) as e:
                        client.read_token("", url)
                    self.assertEqual(e.exception.code, "no_token", url)
                # A token given (or H3CAPP_TOKEN) is used for any machine.
                self.assertEqual(client.read_token("given", "http://192.168.1.20:8420"), "given")
                with unittest.mock.patch.dict(os.environ, {"H3CAPP_TOKEN": "from-env"}):
                    self.assertEqual(client.read_token("", "http://192.168.1.20:8420"), "from-env")
                # Through the node: the fake H3cApp answers on 127.0.0.1, so
                # name it "another machine" and check it saw no token.
                FakeH3cApp.state.pop("authorization", None)
                with unittest.mock.patch.object(client, "is_local", lambda _url: False):
                    with self.assertRaises(client.H3cAppError) as e:
                        self.run_node(token="")
                self.assertEqual(e.exception.code, "no_token")
                self.assertIn("api_token or H3CAPP_TOKEN", str(e.exception))
                self.assertIsNone(FakeH3cApp.state.get("authorization"))

    def test_no_token_file(self):
        missing = os.path.join(HERE, "no-such-token-file")
        with unittest.mock.patch.object(client, "TOKEN_FILE", missing), \
                unittest.mock.patch.dict(os.environ, {"H3CAPP_TOKEN": ""}):
            # H3cApp not running (its token file goes when it quits).
            with self.assertRaises(client.H3cAppError) as e:
                self.run_node(token="", base_url="http://127.0.0.1:9")
            self.assertEqual(e.exception.code, "unreachable")
            # Running, but no token to be had.
            with self.assertRaises(client.H3cAppError) as e:
                self.run_node(token="")
            self.assertEqual(e.exception.code, "no_token")

    def test_wrong_token_says_what_to_do(self):
        with self.assertRaises(client.H3cAppError) as e:
            self.run_node(token="other")
        self.assertIn("Leave api_token empty", str(e.exception))

    def test_progress_bar_follows_the_job(self):
        seen = []

        class ProgressBar:
            def __init__(self, total):
                self.total = total

            def update_absolute(self, value, total=None):
                seen.append((value, total))
        comfy = type(sys)("comfy")
        utils = type(sys)("comfy.utils")
        utils.ProgressBar = ProgressBar
        comfy.utils = utils
        spec = importlib.util.spec_from_file_location("h3capp_jobs", os.path.join(PACKAGE, "__init__.py"),
                                                      submodule_search_locations=[PACKAGE])
        package = importlib.util.module_from_spec(spec)
        with unittest.mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.utils": utils, "h3capp_jobs": package}):
            spec.loader.exec_module(package)
            nodes = sys.modules["h3capp_jobs.nodes"]
            self.run_node(progress=nodes._progress_bar(8))
        self.assertEqual(seen, [(50, 100), (100, 100)])


ENCODED = os.path.expanduser("~/H3cApp-models/issue19-run/out/p1b_cat_encoded.safetensors")


class FakeEncoder(BaseHTTPRequestHandler):
    """GET /api/capabilities, POST /api/encode/text, GET /api/jobs/T1 and its result."""
    state = {}

    def log_message(self, *args):
        pass

    answer = FakeH3cApp.answer

    def do_GET(self):
        s = self.state
        if self.headers.get("Authorization") != "Bearer test-token":
            return self.answer(401, {"code": "unauthorized"})
        if self.path == "/api/capabilities":
            return self.answer(200, s["capabilities"])
        if self.path == "/api/jobs/T1/result":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-safetensors")
            self.send_header("Content-Length", str(len(s["file"])))
            self.end_headers()
            self.wfile.write(s["file"])
            return
        if self.path == "/api/jobs/T1":
            s["polls"] += 1
            state = "completed" if s["polls"] >= 2 else "running"
            job = {"job_id": "T1", "kind": "text_encode", "state": state}
            if state == "completed":
                job["conditioning"] = {"sha256": s["sha"], "rows": 3}
            else:
                job["progress"] = {"fraction": 0.5}
            return self.answer(200, job)
        self.answer(404, {})

    def do_POST(self):
        s = self.state
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/api/cancel":
            s["cancelled"] = json.loads(body)["job_id"]
            return self.answer(200, {"ok": True})
        s["request"] = json.loads(body)
        self.answer(202, {"job_id": "T1", "kind": "text_encode", "state": "running"})


def encode_capabilities(**changes):
    caps = {"available": True, "endpoint": "POST /api/encode/text",
            "gives": {"metadata": {"format_version": "1", "target_space": client.TARGET_SPACE,
                                   "source_profile": client.SOURCE_PROFILE, "modality": "text"}}}
    caps.update(changes)
    return {"api_version": 4, "text_encode": caps}


class EncodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeEncoder)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.bf16, self.rows = client.conditioning_rows(cond(3))
        FakeEncoder.state = {"capabilities": encode_capabilities(), "polls": 0,
                             "file": client.pack_rows(self.bf16, self.rows),
                             "sha": client.rows_digest(self.bf16, self.rows)}

    def encode(self, prompt="  a cat\n", **kw):
        args = dict(base_url=self.url, token="test-token", log=lambda *_: None)
        args.update(kw)
        with unittest.mock.patch.object(client.time, "sleep", lambda _: None):
            return client.encode(prompt, **args)

    def code(self, **kw):
        with self.assertRaises(client.H3cAppError) as caught:
            self.encode(**kw)
        return caught.exception.code

    def test_gives_the_rows_sent(self):
        bf16, rows, job = self.encode()
        self.assertEqual((bf16, rows, job["state"]), (self.bf16, 3, "completed"))
        self.assertEqual(FakeEncoder.state["request"], {"prompt": "a cat"})
        self.encode(client_request_id="c1")
        self.assertEqual(FakeEncoder.state["request"], {"prompt": "a cat", "client_request_id": "c1"})

    def test_refused_before_sending(self):
        self.assertEqual(self.code(prompt="  "), "invalid_params")
        FakeEncoder.state["capabilities"] = {"api_version": 4}
        self.assertEqual(self.code(), "unsupported_version")
        FakeEncoder.state["capabilities"] = encode_capabilities(available=False)
        self.assertEqual(self.code(), "unsupported_model")
        FakeEncoder.state["capabilities"] = encode_capabilities(gives={"metadata": {"source_profile": "qwen3-vl-4b"}})
        self.assertEqual(self.code(), "unsupported_version")
        self.assertNotIn("request", FakeEncoder.state)

    def test_other_rows_than_reported_are_refused(self):
        FakeEncoder.state["sha"] = "0" * 64
        self.assertEqual(self.code(), "digest_mismatch")

    def test_interrupt_cancels_the_job(self):
        class Stop(Exception):
            pass

        def interrupted():
            if FakeEncoder.state["polls"] >= 1:
                raise Stop()
        with self.assertRaises(Stop):
            self.encode(interrupted=interrupted)
        self.assertEqual(FakeEncoder.state["cancelled"], "T1")

    def test_a_file_not_as_described_is_refused(self):
        good = client.pack_rows(self.bf16, self.rows)
        self.assertEqual(client.unpack_rows(good)[:2], (self.bf16, 3))
        header, data = read_safetensors(good)

        def repack(header, data):
            head = json.dumps(header).encode()
            head += b" " * (-len(head) % 8)
            return struct.pack("<Q", len(head)) + head + data
        bad_tags = repack(header, data[:-1] + b"\x00")
        other = dict(header, __metadata__=dict(header["__metadata__"], source_profile="qwen3-vl-4b"))
        no_tags = {k: v for k, v in header.items() if k != "tags"}
        for blob in (bad_tags, repack(other, data), repack(no_tags, data[:-3]), good[:-5], b"", good[:12]):
            with self.assertRaises(client.H3cAppError):
                client.unpack_rows(blob)

    @unittest.skipUnless(os.path.exists(ENCODED), "no file from H3cApp's POST /api/encode/text on this Mac")
    def test_reads_what_h3capp_writes(self):
        # The file the app's C writer (h3_text_rows_write) gave for the cat
        # prompt: read here, with the digest H3cApp reported for it, and
        # packed again as the same rows (the header's key order differs).
        blob = open(ENCODED, "rb").read()
        bf16, rows, source = client.unpack_rows(blob)
        self.assertEqual((rows, source), (35, client.SOURCE_PROFILE))
        self.assertEqual(client.rows_digest(bf16, rows),
                         "27c9523d60be46f8838b854ac51d2662db85a5859bd6cfc8af2e36bcd83f302b")
        self.assertEqual(client.unpack_rows(client.pack_rows(bf16, rows))[:2], (bf16, rows))

    def test_the_node_gives_comfyuis_conditioning(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("no torch on this machine")
        spec = importlib.util.spec_from_file_location("h3capp_jobs", os.path.join(PACKAGE, "__init__.py"),
                                                      submodule_search_locations=[PACKAGE])
        package = importlib.util.module_from_spec(spec)
        with unittest.mock.patch.dict(sys.modules, {"h3capp_jobs": package}):
            spec.loader.exec_module(package)
            nodes = sys.modules["h3capp_jobs.nodes"]
        conditioning = nodes.conditioning_from_rows(self.bf16, self.rows)
        self.assertEqual(client.conditioning_rows(conditioning), (self.bf16, 3))


class WebTests(unittest.TestCase):
    """js/h3capp_video_preview.js: ComfyUI serves it (WEB_DIRECTORY), and a
    run that returns no video takes the previous run's player away and
    shrinks the node back to the height of what is left."""
    SCRIPT = os.path.join(PACKAGE, "js", "h3capp_video_preview.js")

    def test_comfyui_finds_the_script(self):
        comfy = type(sys)("comfy")
        utils = type(sys)("comfy.utils")
        comfy.utils = utils
        spec = importlib.util.spec_from_file_location("h3capp_jobs", os.path.join(PACKAGE, "__init__.py"),
                                                      submodule_search_locations=[PACKAGE])
        package = importlib.util.module_from_spec(spec)
        with unittest.mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.utils": utils, "h3capp_jobs": package}):
            spec.loader.exec_module(package)
        self.assertIn("WEB_DIRECTORY", package.__all__)
        folder = os.path.normpath(os.path.join(PACKAGE, package.WEB_DIRECTORY))
        self.assertEqual(os.listdir(folder), ["h3capp_video_preview.js"])

    def test_a_run_without_video_drops_the_old_player(self):
        import shutil
        import subprocess
        import tempfile
        node = shutil.which("node")
        if not node:
            self.skipTest("no Node.js")
        with open(self.SCRIPT, encoding="utf-8") as f:
            script = f.read()
        head = 'import { app } from "../../scripts/app.js";'
        self.assertIn(head, script)
        script = script.replace(head, "const app = { registerExtension(e) { globalThis.registered = e; } };")
        script += """
const results = [];
function Node() {}
Node.prototype.onExecuted = function (o) { this.seen = (this.seen ?? 0) + 1; return "base"; };
// LiteGraph's sizes: what is left without the player is 160 high.
Node.prototype.computeSize = function () { return [180, 160]; };
Node.prototype.setSize = function (s) { this.size = [s[0], s[1]]; this.resized = (this.resized ?? 0) + 1; };
registered.beforeRegisterNodeDef(Node, { name: "H3cAppVideoFromConditioning" });
function Other() {}
registered.beforeRegisterNodeDef(Other, { name: "SaveImage" });
results.push(Other.prototype.onExecuted === undefined);
const player = () => { const w = { name: "video-preview", type: "video", removed: 0 };
                       w.onRemove = () => { w.removed++; }; return w; };
const n = new Node();
let w = player();
n.widgets = [{ name: "seed" }, w];
n.videoContainer = {}; n.imgs = [{}]; n.previewMediaType = "video";
n.size = [320, 479];
// copy_video=yes: the run's video stays, and so does the height.
results.push(n.onExecuted({ text: ["/o/H3cApp/a.mp4"], images: [{ filename: "a.mp4" }], animated: [true] }) === "base");
results.push(n.widgets.length === 2 && n.videoContainer !== undefined && w.removed === 0);
results.push(n.resized === undefined && n.size[1] === 479);
// auto on the same Mac: only the path, the old player goes.
results.push(n.onExecuted({ text: ["/Movies/b.mp4"] }) === "base");
results.push(n.widgets.length === 1 && n.widgets[0].name === "seed" && w.removed === 1);
results.push(n.videoContainer === undefined && n.imgs === undefined && n.previewMediaType === undefined);
results.push(n.seen === 2);
// ...and the node shrinks to what is left, keeping its width.
results.push(n.resized === 1 && n.size[0] === 320 && n.size[1] === 160);
// No output at all (a cached run's empty message) and no player: nothing breaks.
n.onExecuted(undefined);
results.push(n.widgets.length === 1);
// The user makes the node taller; a run with no player to remove leaves that height.
n.size = [320, 400];
n.onExecuted({ text: ["/Movies/c.mp4"] });
results.push(n.resized === 1 && n.size[1] === 400);
// A player in a node already shorter than computeSize: no growing.
const m = new Node();
m.widgets = [player()]; m.size = [320, 100];
m.onExecuted({ text: ["/Movies/d.mp4"] });
results.push(m.widgets.length === 0 && m.resized === undefined && m.size[1] === 100);
// A node without LiteGraph's sizes (an old frontend): the player still goes.
const bare = { widgets: [player()] };
Node.prototype.onExecuted.call(bare, { text: ["/Movies/e.mp4"] });
results.push(bare.widgets.length === 0);
console.log(JSON.stringify(results));
"""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "check.mjs")
            with open(path, "w", encoding="utf-8") as f:
                f.write(script)
            out = subprocess.run([node, path], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), [True] * 13)


if __name__ == "__main__":
    unittest.main()
