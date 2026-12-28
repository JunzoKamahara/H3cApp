"""Tests of the ComfyUI node's client, without ComfyUI, torch or H3cApp:
python3 -I -m unittest discover -s tools/comfyui/tests -v"""
import hashlib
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

    def sent_params(self):
        return json.loads(FakeH3cApp.state["body"].split(b"application/json\r\n\r\n")[1].split(b"\r\n")[0])

    def test_gguf_int8_stream_goes_only_when_chosen(self):
        FakeH3cApp.state["capabilities"] = capabilities(
            params=dict(capabilities()["external_conditioning"]["params"],
                        gguf_int8_stream={"values": [True, False], "default": "the app's setting"}))
        for choice, sent in (("on", True), ("off", False), (True, True), (False, False)):
            with self.subTest(choice):
                self.run_node(gguf_int8_stream=choice)
                self.assertIs(self.sent_params()["gguf_int8_stream"], sent)
        for choice in ("app setting", None):
            with self.subTest(choice):
                self.run_node(gguf_int8_stream=choice)
                self.assertNotIn("gguf_int8_stream", self.sent_params())

    def test_an_older_h3capp_takes_no_gguf_int8_stream(self):
        with self.assertRaises(client.H3cAppError) as caught:
            self.run_node(gguf_int8_stream="on")
        self.assertEqual(caught.exception.code, "unknown_param")
        self.assertNotIn("body", FakeH3cApp.state)
        with self.assertRaises(client.H3cAppError) as caught:
            self.run_node(gguf_int8_stream="yes")
        self.assertEqual(caught.exception.code, "invalid_params")
        self.assertNotIn("body", FakeH3cApp.state)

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


P2_LATENTS = os.path.expanduser("~/H3cApp-models/issue19-run/out/p2_latents.safetensors")
P2_SHA = "f1b7699e3ca92a1cc6d26721e5c2e68fee08ee505da0f3798569ccd1288a9ce8"


class Nested:
    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True


def small_latent(fill=0.25, latent_t=7, h=2, w=4, audio_t=37):
    """ComfyUI's AV latent as nested lists: 22 frames at 64 x 32."""
    video = [[[[[fill + 0.01 * c] * w for _ in range(h)] for _ in range(latent_t)] for c in range(24)]]
    audio = [[[[-fill] * audio_t for _ in range(2)] for _ in range(32)]]
    return {"samples": Nested((video, audio))}


class LatentFormatTests(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual([client.frames_for_latent_t(t) for t in (7, 17, 107)], [22, 56, 362])
        self.assertEqual([client.frames_for_latent_t(t) for t in (2, 6, 8)], [None, None, None])
        for frames in range(22, 363, 17):
            self.assertEqual(client.audio_latent_t(frames), round(frames * 5 / 3))
        self.assertEqual(client.check_latent_shape(17, 24, 42, 93), (56, 672, 384))
        self.assertEqual(client.check_latent_shape(107, 48, 84, 603), (362, 1344, 768))
        for dims in [(112, 48, 84, 612), (17, 24, 43, 93), (17, 25, 42, 93), (17, 50, 84, 93), (17, 24, 42, 94)]:
            with self.subTest(dims), self.assertRaises(client.H3cAppError) as e:
                client.check_latent_shape(*dims)
            self.assertEqual(e.exception.code, "invalid_latents")

    def test_pack_and_unpack(self):
        video, audio, dims = client.latent_arrays(small_latent())
        self.assertEqual(dims, (7, 2, 4, 37))
        self.assertEqual(len(video), 24 * 7 * 2 * 4 * 4)
        self.assertEqual(struct.unpack("<f", video[:4])[0], 0.25)
        blob = client.pack_latents(video, audio, dims)
        header, data = read_safetensors(blob)
        self.assertEqual(header["__metadata__"], {"format_version": "1", "latent_space": "minimax-h3-av-normalized",
                                                  "model_family": "minimax-h3", "frames": "22", "fps": "24",
                                                  "width": "64", "height": "32"})
        self.assertEqual(header["video_latent"]["shape"], [24, 7, 2, 4])
        self.assertEqual(header["audio_latent"]["shape"], [32, 2, 37])
        self.assertEqual(struct.unpack("<Q", blob[:8])[0] % 8, 0)
        self.assertEqual(client.unpack_latents(blob), (video, audio, dims))

    def test_refusals(self):
        def latent(**change):
            value = small_latent()
            value.update(change)
            return value
        video, audio = small_latent()["samples"].tensors
        cases = {
            "not a dict": [video],
            "video only": {"samples": video},
            "three tensors": latent(samples=Nested((video, audio, audio))),
            "noise mask": latent(noise_mask=[1.0]),
            "batch 2": latent(samples=Nested((video * 2, audio))),
            "16 channels": latent(samples=Nested(([video[0][:16]], audio))),
            "audio 1 channel": latent(samples=Nested((video, [[audio[0][0]]]))),
            "wrong audio length": latent(samples=Nested((video, [[[row[:-1] for row in c] for c in audio[0]]]))),
            "6 frames": small_latent(latent_t=6),
            "not finite": small_latent(fill=float("nan")),
        }
        for name, value in cases.items():
            with self.subTest(name), self.assertRaises(client.H3cAppError) as e:
                client.latent_arrays(value)
            self.assertEqual(e.exception.code, "invalid_latents")

    def test_reads_what_h3capp_writes(self):
        # The file H3cApp gave for "output": "latent" in the P2-2 check (cat
        # rows, 56 frames at 672 x 384), with the digest it reported.
        if not os.path.exists(P2_LATENTS):
            self.skipTest("no P2-2 latents on this machine")
        with open(P2_LATENTS, "rb") as f:
            blob = f.read()
        video, audio, dims = client.unpack_latents(blob)
        self.assertEqual(dims, (17, 24, 42, 93))
        self.assertEqual(client.latents_digest(video, audio, dims), P2_SHA)
        self.assertEqual(client.unpack_latents(client.pack_latents(video, audio, dims)), (video, audio, dims))

    def test_files_not_as_described(self):
        video, audio, dims = client.latent_arrays(small_latent())
        good = client.pack_latents(video, audio, dims)
        n = struct.unpack("<Q", good[:8])[0]
        header = json.loads(good[8:8 + n])

        def repack(change):
            h = json.loads(json.dumps(header))
            change(h)
            head = json.dumps(h).encode()
            head += b" " * (-len(head) % 8)
            return struct.pack("<Q", len(head)) + head + good[8 + n:]
        cases = {
            "cut short": good[:-4],
            "other family": repack(lambda h: h["__metadata__"].update(model_family="ltx")),
            "frames": repack(lambda h: h["__metadata__"].update(frames="39")),
            "f16": repack(lambda h: h["video_latent"].update(dtype="F16")),
            "extra tensor": repack(lambda h: h.update(x={"dtype": "F32", "shape": [0], "data_offsets": [0, 0]})),
            "huge header": struct.pack("<Q", 1 << 40) + good[8:],
        }
        for name, blob in cases.items():
            with self.subTest(name), self.assertRaises(client.H3cAppError) as e:
                client.unpack_latents(blob)
            self.assertEqual(e.exception.code, "invalid_latents")


class FakeLatentApp(BaseHTTPRequestHandler):
    """"output": "latent" and POST /api/decode: capabilities, the two jobs
    (L1 latents, D1 decode) and their results."""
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
        if self.path in ("/api/jobs/L1/result", "/api/jobs/D1/result"):
            data = s["latents_file"] if self.path.startswith("/api/jobs/L1") else b"MP4"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            if self.path.startswith("/api/jobs/D1"):
                self.send_header("Content-Disposition", 'attachment; filename="20261225-170000_seed0.mp4"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path in ("/api/jobs/L1", "/api/jobs/D1"):
            s["polls"] += 1
            done = s["polls"] >= 2
            job_id = self.path.rsplit("/", 1)[1]
            job = {"job_id": job_id, "kind": "latent" if job_id == "L1" else "decode",
                   "state": "completed" if done else "running", "progress": {"fraction": 0.5}}
            if job_id == "L1" and done:
                job["latents"] = {"sha256": s["reported"]}
            if job_id == "D1":
                job["latents"] = {"sha256": s["reported"]}
                job["result"] = "/Movies/p/20261225-170000_seed0.mp4" if done else None
            return self.answer(200, job)
        self.answer(404, {})

    def do_POST(self):
        s = self.state
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/api/cancel":
            s["cancelled"] = json.loads(body)["job_id"]
            return self.answer(200, {"ok": True})
        s.setdefault("posts", []).append((self.path, self.headers["Content-Type"], body))
        if self.path == "/api/generate":
            record = {"sha256": s["rows_sha"]}
            if b'name="latent"' in body:
                record["initial_latents"] = {"sha256": s.get("initial_taken", s["accepted"])}
            return self.answer(202, {"job_id": "L1", "kind": "latent", "state": "running",
                                     "external_conditioning": record})
        if self.path == "/api/decode":
            return self.answer(202, {"job_id": "D1", "kind": "decode", "state": "running",
                                     "latents": {"sha256": s["accepted"]}})
        if self.path == "/api/encode/video":
            boundary = self.headers["Content-Type"].split("boundary=")[1].encode()
            part = body.split(b'name="frames"')[1].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--" + boundary, 1)[0]
            return self.answer(202, {"job_id": "L1", "kind": "encode_video", "state": "running",
                                     "source": {"kind": "frames",
                                                "sha256": s.get("frames_taken") or hashlib.sha256(part).hexdigest()}})
        self.answer(404, {})


def latent_capabilities(output=True, decode=True, available=True, regenerate=True, encode=True, silence=True):
    caps = capabilities()
    if encode:
        caps["encode_video"] = {"available": available, "endpoint": "POST /api/encode/video",
                                "parts": {"frames": {"max_bytes": 1123000000}},
                                "format": {"metadata": {"format_version": ["1"],
                                                        "latent_space": ["minimax-h3-av-normalized"],
                                                        "model_family": ["minimax-h3"]}}}
    params = caps["external_conditioning"]["params"]
    if output:
        params["output"] = {"values": ["video", "latent"]}
    if regenerate:
        params["denoise"] = {"min_exclusive": 0, "max": 1, "default": 1}
        if silence:
            params["denoise"]["all_zero_audio"] = "silence"
        caps["external_conditioning"].setdefault("parts", {})["latent"] = {"required": False, "max_bytes": 41636616}
    caps["external_conditioning"]["result"] = {"file": "GET /api/jobs/{job_id}/result"}
    if decode:
        caps["decode"] = {"available": available, "endpoint": "POST /api/decode",
                          "parts": {"latent": {"max_bytes": 41636616}},
                          "format": {"metadata": {"format_version": ["1"], "latent_space": ["minimax-h3-av-normalized"],
                                                  "model_family": ["minimax-h3"]}},
                          "result": {"file": "GET /api/jobs/{job_id}/result (the MP4 itself)"}}
    return caps


class LatentClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLatentApp)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.video, self.audio, self.dims = client.latent_arrays(small_latent())
        sha = client.latents_digest(self.video, self.audio, self.dims)
        bf16, rows = client.conditioning_rows(cond(3))
        FakeLatentApp.state = {"capabilities": latent_capabilities(), "polls": 0, "reported": sha, "accepted": sha,
                               "latents_file": client.pack_latents(self.video, self.audio, self.dims),
                               "rows_sha": client.rows_digest(bf16, rows)}

    def call(self, fn, *args, **kw):
        kw = dict(dict(base_url=self.url, token="test-token", log=lambda *_: None), **kw)
        with unittest.mock.patch.object(client.time, "sleep", lambda _: None):
            return fn(*args, **kw)

    def code(self, fn, *args, **kw):
        with self.assertRaises(client.H3cAppError) as caught:
            self.call(fn, *args, **kw)
        return caught.exception.code

    def latent_run(self, **kw):
        return self.call(client.run, cond(3), seconds=1, size_profile="landscape-medium", steps=8, seed=1,
                         output="latent", **kw)

    def test_a_generation_stops_at_the_latents(self):
        (video, audio, dims), job = self.latent_run()
        self.assertEqual((video, audio, dims, job["job_id"]), (self.video, self.audio, self.dims, "L1"))
        path, content_type, body = FakeLatentApp.state["posts"][0]
        self.assertEqual(path, "/api/generate")
        params = json.loads(body.split(b"application/json\r\n\r\n")[1].split(b"\r\n")[0])
        self.assertEqual(params["output"], "latent")

    def test_latents_other_than_reported_are_refused(self):
        FakeLatentApp.state["reported"] = "0" * 64
        self.assertEqual(self.code(self.latent_run), "digest_mismatch")

    def test_an_older_h3capp_cannot_stop_at_the_latents(self):
        FakeLatentApp.state["capabilities"] = latent_capabilities(output=False)
        self.assertEqual(self.code(self.latent_run), "unsupported_version")
        self.assertNotIn("posts", FakeLatentApp.state)

    def test_a_bad_output_value(self):
        self.assertEqual(self.code(client.run, cond(3), output="png"), "invalid_params")

    def test_decode_sends_the_latents_once(self):
        path, job = self.call(client.decode, small_latent())
        self.assertEqual((path, job["job_id"]), ("/Movies/p/20261225-170000_seed0.mp4", "D1"))
        posts = FakeLatentApp.state["posts"]
        self.assertEqual(len(posts), 1)
        url, content_type, body = posts[0]
        self.assertEqual(url, "/api/decode")
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        self.assertIn(b'name="latent"; filename="latent.safetensors"', body)
        sent = body.split(b"application/octet-stream\r\n\r\n")[1].rsplit(b"\r\n--", 1)[0]
        self.assertEqual(sent, FakeLatentApp.state["latents_file"])
        self.assertEqual(json.loads(body.split(b"application/json\r\n\r\n")[1].split(b"\r\n")[0]), {})

    def test_decode_downloads_with_copy_video(self):
        with tempfile.TemporaryDirectory() as folder:
            path, job = self.call(client.decode, small_latent(), copy_video="yes", output_dir=folder)
            self.assertEqual(path, os.path.join(folder, "20261225-170000_seed0.mp4"))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"MP4")

    def test_decode_refusals_before_sending(self):
        cases = {
            "no decode": (latent_capabilities(decode=False), "unsupported_version"),
            "other model": (latent_capabilities(available=False), "unsupported_model"),
        }
        for name, (caps, code) in cases.items():
            with self.subTest(name):
                FakeLatentApp.state["capabilities"] = caps
                FakeLatentApp.state.pop("posts", None)
                self.assertEqual(self.code(client.decode, small_latent()), code)
                self.assertNotIn("posts", FakeLatentApp.state)
        self.assertEqual(self.code(client.decode, {"samples": [[0.0]]}), "invalid_latents")

    def parts(self, body, content_type):
        boundary = content_type.split("boundary=")[1].encode()
        found = {}
        for piece in body.split(b"--" + boundary)[1:-1]:
            head, data = piece[2:].split(b"\r\n\r\n", 1)
            name = head.split(b'name="')[1].split(b'"')[0].decode()
            found[name] = data[:-2]
        return found

    def test_regenerating_sends_the_latent_and_denoise(self):
        (video, audio, dims), job = self.latent_run(latent=small_latent(), denoise=0.6)
        self.assertEqual(job["job_id"], "L1")
        path, content_type, body = FakeLatentApp.state["posts"][0]
        parts = self.parts(body, content_type)
        self.assertEqual(sorted(parts), ["latent", "params", "positive_conditioning"])
        params = json.loads(parts["params"])
        # The size and length are the latent's own: neither is sent.
        self.assertEqual(params, {"kind": "video", "steps": 8, "denoise": 0.6, "seed": 1, "output": "latent"})
        self.assertEqual(parts["latent"], FakeLatentApp.state["latents_file"])
        # Without a latent nothing changes.
        FakeLatentApp.state["posts"] = []
        self.latent_run()
        path, content_type, body = FakeLatentApp.state["posts"][0]
        parts = self.parts(body, content_type)
        self.assertEqual(sorted(parts), ["params", "positive_conditioning"])
        self.assertNotIn("denoise", json.loads(parts["params"]))

    def test_other_latents_taken_cancel(self):
        FakeLatentApp.state["initial_taken"] = "2" * 64
        self.assertEqual(self.code(self.latent_run, latent=small_latent(), denoise=0.5), "digest_mismatch")
        self.assertEqual(FakeLatentApp.state["cancelled"], "L1")

    def test_regenerating_refusals_before_sending(self):
        FakeLatentApp.state["capabilities"] = latent_capabilities(regenerate=False)
        self.assertEqual(self.code(self.latent_run, latent=small_latent()), "unsupported_version")
        FakeLatentApp.state["capabilities"] = latent_capabilities()
        for denoise in (0, -0.5, 1.5):
            self.assertEqual(self.code(self.latent_run, latent=small_latent(), denoise=denoise), "invalid_params")
        self.assertEqual(self.code(self.latent_run, latent=small_latent(), pi_h3_adapter="pi"), "unsupported_param")
        # All-zero sound: an H3cApp that keeps it as it is (a hum) is refused.
        FakeLatentApp.state["capabilities"] = latent_capabilities(silence=False)
        self.assertEqual(self.code(self.latent_run, latent=self.silent_latent()), "unsupported_version")
        self.assertNotIn("posts", FakeLatentApp.state)

    @staticmethod
    def silent_latent():
        silent = small_latent()
        silent["samples"].tensors[1] = [[[[0.0] * 37 for _ in range(2)] for _ in range(32)]]
        return silent

    def test_an_all_zero_sound_is_sent_to_an_h3capp_that_makes_it_silent(self):
        silent = self.silent_latent()
        video, audio, dims = client.latent_arrays(silent)
        FakeLatentApp.state["initial_taken"] = client.latents_digest(video, audio, dims)
        logged = []
        (out_video, out_audio, out_dims), job = self.latent_run(latent=silent, denoise=0.6, log=logged.append)
        self.assertEqual(job["job_id"], "L1")
        body = FakeLatentApp.state["posts"][0][2]
        self.assertIn(b'name="latent"', body)
        self.assertIn(client.pack_latents(video, audio, dims), body)
        self.assertTrue(any("sound will be silent" in line for line in logged), logged)

    def test_decode_read_other_latents_cancels(self):
        FakeLatentApp.state["accepted"] = "1" * 64
        self.assertEqual(self.code(client.decode, small_latent()), "digest_mismatch")
        self.assertEqual(FakeLatentApp.state["cancelled"], "D1")


class LatentNodeTests(unittest.TestCase):
    def nodes(self):
        spec = importlib.util.spec_from_file_location("h3capp_jobs", os.path.join(PACKAGE, "__init__.py"),
                                                      submodule_search_locations=[PACKAGE])
        package = importlib.util.module_from_spec(spec)
        with unittest.mock.patch.dict(sys.modules, {"h3capp_jobs": package}):
            spec.loader.exec_module(package)
            return package, sys.modules["h3capp_jobs.nodes"]

    def test_the_nodes_are_registered(self):
        package, nodes = self.nodes()
        for name in ("H3cAppLatentFromConditioning", "H3cAppDecodeLatent"):
            self.assertIn(name, package.NODE_CLASS_MAPPINGS)
            self.assertIn(name, package.NODE_DISPLAY_NAME_MAPPINGS)
        latent = nodes.H3cAppLatentFromConditioning
        self.assertEqual(latent.RETURN_TYPES, ("LATENT", "STRING"))
        inputs = latent.INPUT_TYPES()
        self.assertFalse(any(p.endswith("-x2") for p in inputs["required"]["size_profile"][0]))
        self.assertNotIn("copy_video", inputs["optional"])
        self.assertIn("pi_h3_adapter", inputs["optional"])
        decode = nodes.H3cAppDecodeLatent
        self.assertEqual(decode.INPUT_TYPES()["required"]["latent"][0], "LATENT")
        self.assertTrue(decode.OUTPUT_NODE)

    def test_the_example_workflows_name_real_inputs(self):
        package, _ = self.nodes()
        folder = os.path.join(PACKAGE, "example_workflows")
        for name in sorted(os.listdir(folder)):
            if not name.endswith("_api.json"):
                continue
            with self.subTest(name), open(os.path.join(folder, name), encoding="utf-8") as f:
                graph = json.load(f)
            for node in graph.values():
                cls = package.NODE_CLASS_MAPPINGS.get(node["class_type"])
                if cls is None:
                    continue  # ComfyUI's own nodes
                types = cls.INPUT_TYPES()
                known = set(types["required"]) | set(types.get("optional", {}))
                self.assertLessEqual(set(node["inputs"]), known, name)
                self.assertLessEqual(set(types["required"]), set(node["inputs"]), name)

    def test_the_sites_workflows_are_the_examples(self):
        # docs/comfyui.html offers these for download: they must stay the node's own examples.
        site = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "docs", "assets", "comfyui")
        folder = os.path.join(PACKAGE, "example_workflows")
        examples = sorted(n for n in os.listdir(folder) if n.endswith(".json") and not n.endswith("_api.json"))
        self.assertEqual(sorted(n for n in os.listdir(site) if n.endswith(".json")), examples)
        for name in examples:
            with self.subTest(name), open(os.path.join(folder, name), "rb") as a, open(os.path.join(site, name), "rb") as b:
                self.assertEqual(a.read(), b.read())

    def test_latents_go_back_and_forth_as_comfyuis(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("no torch on this machine")
        _, nodes = self.nodes()
        video, audio, dims = client.latent_arrays(small_latent())
        latent = nodes.latent_from_arrays(video, audio, dims)
        v, a = latent["samples"].tensors
        self.assertEqual((list(v.shape), list(a.shape)), ([1, 24, 7, 2, 4], [1, 32, 2, 37]))
        self.assertEqual(client.latent_arrays(latent), (video, audio, dims))


class WebTests(unittest.TestCase):
    """js/h3capp_video_preview.js: ComfyUI serves it (WEB_DIRECTORY), and a
    run that returns no video, fails or is stopped takes the previous run's
    player away (and the video ComfyUI keeps for the node id) and shrinks the
    node back to the height of what is left."""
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
        api_head = 'import { api } from "../../scripts/api.js";'
        self.assertIn(head, script)
        self.assertIn(api_head, script)
        script = script.replace(head, "const app = { registerExtension(e) { globalThis.registered = e; } };")
        script = script.replace(api_head, "const listeners = {};\n"
                                "const api = { addEventListener(n, f) { (listeners[n] ??= []).push(f); } };")
        script += """
const results = [];
function Node() {}
Node.prototype.onExecuted = function (o) { this.seen = (this.seen ?? 0) + 1; return "base"; };
// LiteGraph's sizes: what is left without the player is 160 high.
Node.prototype.computeSize = function () { return [180, 160]; };
Node.prototype.setSize = function (s) { this.size = [s[0], s[1]]; this.resized = (this.resized ?? 0) + 1; };
registered.beforeRegisterNodeDef(Node, { name: "H3cAppVideoFromConditioning" });
function Decode() {}
Decode.prototype.onExecuted = function () { return "decode"; };
registered.beforeRegisterNodeDef(Decode, { name: "H3cAppDecodeLatent" });
const d = new Decode();
d.widgets = [{ name: "video-preview", type: "video" }];
results.push(d.onExecuted({ text: ["/Movies/f.mp4"] }) === "decode" && d.widgets.length === 0);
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
// A failed or stopped run of the node: no onExecuted, the message takes the player away.
const graphNodes = {};
app.graph = { getNodeById(id) { return graphNodes[id] ?? null; } };
const kept7 = { text: ["/o/H3cApp/a.mp4"], images: [{ filename: "a.mp4" }], animated: [true] };
app.nodeOutputs = { "7": kept7, "10": { images: [{ filename: "k.mp4" }], animated: [true] } };
// ComfyUI's loadGraphData: the nodes come in, then the tab's kept outputs.
let restoreOnLoad = null;
const loadGraphData = async function (graphJson) {
    this.loads = (this.loads ?? 0) + 1;
    if (graphJson === "broken") throw new Error("bad graph");
    restoreOnLoad?.();
    return "loaded";
};
app.loadGraphData = loadGraphData;
registered.setup();
results.push(listeners.execution_error?.length === 1 && listeners.execution_interrupted?.length === 1);
// setup wraps loadGraphData once (a second setup does not wrap it again).
const wrappedLoad = app.loadGraphData;
registered.setup();
results.push(wrappedLoad !== loadGraphData && app.loadGraphData === wrappedLoad && wrappedLoad.h3cappChecksVideos === true);
const failed = new Decode();
failed.comfyClass = "H3cAppDecodeLatent";
failed.id = 7;
failed.widgets = [{ name: "timeout_seconds" }, player()];
failed.size = [320, 359];
failed.computeSize = () => [320, 150];
failed.setSize = function (s) { this.size = [s[0], s[1]]; };
graphNodes[7] = failed;
const fire = (name, detail) => listeners[name].forEach((f) => f({ detail }));
fire("execution_error", { node_id: "7", node_type: "H3cAppDecodeLatent", exception_message: "H3cApp [invalid_latents]" });
results.push(failed.widgets.length === 1 && failed.size[1] === 150);
// ...and the video ComfyUI keeps for id 7 goes with it (a tab shown again
// would draw it back), the text stays.
// The entry is replaced as a whole (app.nodeOutputs passes its own sets to the store).
const left7 = app.nodeOutputs["7"];
results.push(left7 !== kept7 && !("images" in left7) && !("animated" in left7) && left7.text[0] === "/o/H3cApp/a.mp4");
const stopped = new Node();
stopped.type = "H3cAppVideoFromConditioning";
stopped.widgets = [player()];
graphNodes[8] = stopped;
fire("execution_interrupted", { node_id: "8", node_type: "H3cAppVideoFromConditioning" });
results.push(stopped.widgets.length === 0);
// Another node's error, an unknown id and a subgraph id leave players alone.
const save = { type: "SaveVideo", widgets: [player()] };
graphNodes[9] = save;
const kept = new Decode();
kept.comfyClass = "H3cAppDecodeLatent";
kept.widgets = [player()];
graphNodes[10] = kept;
fire("execution_error", { node_id: "9", node_type: "SaveVideo" });
fire("execution_error", { node_id: "99" });
fire("execution_interrupted", { node_id: "12:5" });
fire("execution_error", undefined);
results.push(save.widgets.length === 1 && kept.widgets.length === 1);
results.push(app.nodeOutputs["10"].images.length === 1);
// A graph loaded: an H3cApp node without video output drops a video left
// under its id by another graph's node; the video nodes keep theirs.
app.nodeOutputs["2"] = { images: [{ filename: "v.mp4" }], animated: [true] };
const latentNode = { id: 2, comfyClass: "H3cAppLatentFromConditioning", widgets: [player()] };
registered.loadedGraphNode(latentNode);
// An entry with only a video goes as a whole.
results.push(!("2" in app.nodeOutputs) && latentNode.widgets.length === 0);
const videoNode = { id: 10, comfyClass: "H3cAppDecodeLatent", widgets: [player()] };
registered.loadedGraphNode(videoNode);
const otherNode = { id: 11, type: "SaveVideo", widgets: [player()] };
app.nodeOutputs["11"] = { images: [{ filename: "s.mp4" }] };
registered.loadedGraphNode(otherNode);
results.push(videoNode.widgets.length === 1 && app.nodeOutputs["10"].images.length === 1
             && otherNode.widgets.length === 1 && app.nodeOutputs["11"].images.length === 1);
// The tab's kept outputs come back after loadedGraphNode (ComfyUI's order):
// the check after the current task drops them, the video node keeps its own.
const latent3 = { id: 3, comfyClass: "H3cAppLatentFromConditioning", widgets: [] };
const video4 = { id: 4, comfyClass: "H3cAppVideoFromConditioning", widgets: [] };
app.graph._nodes = [latent3, video4];
registered.loadedGraphNode(latent3);
app.nodeOutputs["3"] = { text: ["latent"], images: [{ filename: "old.mp4" }], animated: [true] };
latent3.widgets.push(player());
app.nodeOutputs["4"] = { images: [{ filename: "own.mp4" }], animated: [true] };
const tick = () => new Promise((r) => setTimeout(r, 0));
await tick();
results.push(app.nodeOutputs["3"].text[0] === "latent" && !("images" in app.nodeOutputs["3"])
             && latent3.widgets.length === 0 && app.nodeOutputs["4"].images.length === 1);
// A graph loaded into the same tab: when loadGraphData has finished, the
// node without video has none, an entry with only a video goes; the result
// and the error of loadGraphData pass through.
restoreOnLoad = () => { app.nodeOutputs["3"] = { images: [{ filename: "old.mp4" }], animated: [true] };
                        latent3.widgets.push(player()); };
const loaded = await app.loadGraphData("graph");
results.push(loaded === "loaded" && app.loads === 1 && !("3" in app.nodeOutputs) && latent3.widgets.length === 0
             && app.nodeOutputs["4"].images.length === 1);
let thrown = null;
try { await app.loadGraphData("broken"); } catch (e) { thrown = e.message; }
results.push(thrown === "bad graph" && !("3" in app.nodeOutputs) && latent3.widgets.length === 0);
// A view like ComfyUI's: deletes and sets on it reach the store.
restoreOnLoad = null;
const store = { "3": { text: ["t"], images: [{ filename: "x.mp4" }] } };
const calls = [];
app.nodeOutputs = new Proxy(store, {
    set(t, k, v) { calls.push("set " + k); t[k] = v; return true; },
    deleteProperty(t, k) { calls.push("delete " + k); delete t[k]; return true; },
});
await app.loadGraphData("graph-without-restore");
results.push(calls.join(",") === "delete 3,set 3" && store["3"].text[0] === "t" && !("images" in store["3"]));
// No nodeOutputs at all (an old frontend), or no id: nothing breaks.
delete app.nodeOutputs;
registered.loadedGraphNode({ comfyClass: "H3cAppTextEncode", widgets: [] });
const plain = new Decode(); plain.widgets = [player()];
plain.onExecuted({ text: ["/Movies/g.mp4"] });
results.push(plain.widgets.length === 0);
console.log(JSON.stringify(results));
"""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "check.mjs")
            with open(path, "w", encoding="utf-8") as f:
                f.write(script)
            out = subprocess.run([node, path], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), [True] * 28)


if __name__ == "__main__":
    unittest.main()


class EncodeVideoTests(unittest.TestCase):
    """H3cApp Encode Video (P2-5): frames and sound packed as POST
    /api/encode/video takes them, the job, and the digests both ways."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLatentApp)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.video, self.audio, self.dims = client.latent_arrays(small_latent())
        sha = client.latents_digest(self.video, self.audio, self.dims)
        FakeLatentApp.state = {"capabilities": latent_capabilities(), "polls": 0, "reported": sha, "accepted": sha,
                               "latents_file": client.pack_latents(self.video, self.audio, self.dims)}
        # A tiny size so that nested lists stay quick.
        patcher = unittest.mock.patch.dict(client.PROFILE_SIZES, {"tiny": (4, 2)})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def images(count, width=4, height=2, value=0.5):
        return [[[[value, value / 2, 1.0] for _ in range(width)] for _ in range(height)] for _ in range(count)]

    def call(self, fn, *args, **kw):
        kw = dict(dict(base_url=self.url, token="test-token", log=lambda *_: None), **kw)
        with unittest.mock.patch.object(client.time, "sleep", lambda _: None):
            return fn(*args, **kw)

    def code(self, fn, *args, **kw):
        with self.assertRaises(client.H3cAppError) as caught:
            self.call(fn, *args, **kw)
        return caught.exception.code

    def test_frames_and_sound(self):
        self.assertEqual([client.aligned_frames(s) for s in (1, 2, 5, 15)], [39, 56, 124, 362])
        self.assertEqual(client.profile_for(1920, 1080), (672, 384))
        self.assertEqual(client.profile_for(1080, 1920), (384, 672))
        self.assertEqual(client.profile_for(500, 520), (512, 512))
        self.assertEqual(client.profile_for(10, 10, "landscape-large"), (960, 544))
        with self.assertRaises(client.H3cAppError):
            client.profile_for(10, 10, "landscape-large-x2")
        rgb, frames, width, height = client.frames_of_images(self.images(30), "tiny")
        self.assertEqual((frames, width, height, len(rgb)), (22, 4, 2, 22 * 2 * 4 * 3))
        self.assertEqual(rgb[:3], bytes([128, 64, 255]))
        rgb, frames, _, _ = client.frames_of_images(self.images(1), "tiny", still_seconds=1)
        self.assertEqual((frames, len(rgb)), (39, 39 * 24))
        for bad in (self.images(21), self.images(0), [[[0.5]]]):
            with self.assertRaises(client.H3cAppError):
                client.frames_of_images(bad, "tiny")
        with self.assertRaises(client.H3cAppError):  # resizing needs torch
            client.frames_of_images(self.images(22, width=8), "tiny")
        # Mono at 32 kHz: both channels, cut to the frames' length.
        mono = {"waveform": [[[0.25] * 40000]], "sample_rate": 32000}
        pcm, samples = client.pcm_of_audio(mono, 22)
        self.assertEqual(samples, 37 * 800)
        self.assertEqual(len(pcm), 2 * samples * 4)
        self.assertEqual(struct.unpack("<f", pcm[-4:])[0], 0.25)
        self.assertEqual(client.pcm_of_audio(None, 22), (None, 0))
        for bad in ({"waveform": [[[0.1] * 10]], "sample_rate": 48000}, {"waveform": [[[float("nan")]]],
                    "sample_rate": 32000}, {"sample_rate": 32000}, [1, 2]):
            with self.assertRaises(client.H3cAppError):
                client.pcm_of_audio(bad, 22)
        blob = client.pack_frames(b"\0" * 24 * 22, 22, 4, 2, pcm, samples)
        n = struct.unpack("<Q", blob[:8])[0]
        header = json.loads(blob[8:8 + n])
        self.assertEqual(n % 8, 0)
        self.assertEqual(header["frames"], {"dtype": "U8", "shape": [22, 2, 4, 3], "data_offsets": [0, 528]})
        self.assertEqual(header["audio"]["shape"], [2, samples])
        self.assertEqual(header["__metadata__"], {"fps": "24", "sample_rate": "32000"})
        self.assertEqual(len(blob), 8 + n + 528 + len(pcm))
        silent = client.pack_frames(b"\0" * 528, 22, 4, 2)
        silent = json.loads(silent[8:8 + struct.unpack("<Q", silent[:8])[0]])
        self.assertEqual(silent["__metadata__"], {"fps": "24"})
        self.assertNotIn("audio", silent)

    def test_the_latents_come_back_checked(self):
        mono = {"waveform": [[[0.25] * 1000]], "sample_rate": 32000}
        (video, audio, dims), job = self.call(client.encode_video, self.images(22), mono, size_profile="tiny")
        self.assertEqual((video, audio, dims, job["job_id"]), (self.video, self.audio, self.dims, "L1"))
        path, content_type, body = FakeLatentApp.state["posts"][0]
        self.assertEqual(path, "/api/encode/video")
        self.assertIn(b'name="frames"', body)
        self.assertNotIn(b'name="media"', body)
        # Latents other than the ones reported.
        FakeLatentApp.state.update(polls=0, reported="0" * 64)
        self.assertEqual(self.code(client.encode_video, self.images(22), size_profile="tiny"), "digest_mismatch")
        # Frames other than the ones sent: cancelled.
        FakeLatentApp.state.update(polls=0, reported=client.latents_digest(self.video, self.audio, self.dims),
                                   frames_taken="1" * 64)
        self.assertEqual(self.code(client.encode_video, self.images(22), size_profile="tiny"), "digest_mismatch")
        self.assertEqual(FakeLatentApp.state["cancelled"], "L1")

    def test_refused_before_sending(self):
        FakeLatentApp.state["capabilities"] = latent_capabilities(encode=False)
        self.assertEqual(self.code(client.encode_video, self.images(22), size_profile="tiny"), "unsupported_version")
        FakeLatentApp.state["capabilities"] = latent_capabilities(available=False)
        self.assertEqual(self.code(client.encode_video, self.images(22), size_profile="tiny"), "unsupported_model")
        FakeLatentApp.state["capabilities"] = latent_capabilities()
        FakeLatentApp.state["capabilities"]["encode_video"]["parts"]["frames"]["max_bytes"] = 100
        self.assertEqual(self.code(client.encode_video, self.images(22), size_profile="tiny"), "part_too_large")
        self.assertNotIn("posts", FakeLatentApp.state)

    def test_the_node(self):
        sys.modules.pop("h3capp_jobs", None)
        spec = importlib.util.spec_from_file_location("h3capp_jobs", os.path.join(PACKAGE, "__init__.py"),
                                                      submodule_search_locations=[PACKAGE])
        package = importlib.util.module_from_spec(spec)
        sys.modules["h3capp_jobs"] = package
        spec.loader.exec_module(package)
        node = package.NODE_CLASS_MAPPINGS["H3cAppEncodeVideo"]
        self.assertEqual(package.NODE_DISPLAY_NAME_MAPPINGS["H3cAppEncodeVideo"], "H3cApp Encode Video (MiniMax H3)")
        types = node.INPUT_TYPES()
        self.assertEqual(set(types["required"]), {"images", "size_profile"})
        sizes = types["required"]["size_profile"][0]
        self.assertEqual(sizes[0], "auto")
        self.assertFalse(any(p.endswith("-x2") for p in sizes))
        self.assertEqual(set(types["optional"]), {"audio", "still_seconds", "server_url", "api_token", "timeout_seconds"})
        self.assertEqual(node.RETURN_TYPES, ("LATENT", "STRING"))
