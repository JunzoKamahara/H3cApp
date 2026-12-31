"""Offline CLI checks. Run with python3 tests/test_h3capp_skill.py."""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "skills/h3capp/scripts/h3capp.py"
spec = importlib.util.spec_from_file_location("h3capp", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
READ_TOKEN = cli.read_token


def response(body, status=200):
    stream = io.BytesIO(json.dumps(body).encode())
    if status >= 400:
        return urllib.error.HTTPError("http://localhost/", status, "Error", {}, stream)
    stream.status = status
    return stream


class SkillCLI(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.http = self.replace(cli.urllib.request, "urlopen")
        self.http.side_effect = AssertionError("unexpected request")
        self.replace(cli.time, "monotonic", side_effect=lambda: self.now)
        self.replace(cli.time, "sleep", side_effect=self.advance)
        self.replace(cli, "read_token", return_value="test-only")

    def replace(self, obj, name, **kwargs):
        p = patch.object(obj, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def advance(self, delta):
        self.now += delta

    def invoke(self, *args, body=None):
        out, err = io.StringIO(), io.StringIO()
        argv = [str(SCRIPT), *args]
        if body is not None:
            argv.extend(["--json", "-"])
        with patch.object(sys, "argv", argv), patch.object(sys, "stdin", io.StringIO(json.dumps(body))):
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    code = cli.main()
                except SystemExit as exc:
                    code = exc.code
        self.assertNotIn("test-only", out.getvalue() + err.getvalue())
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def posted(self):
        return [json.loads(call.args[0].data) for call in self.http.call_args_list
                if call.args[0].get_method() == "POST"]

    def test_cancel_requires_an_id(self):
        self.assertEqual(self.invoke("cancel"), 2)
        self.assertEqual(self.invoke("cancel", " "), 2)
        for path in ("/api/cancel", "api/cancel?source=cli", "/api/%63ancel"):
            for body in (None, {}, [], {"job_id": 1}, {"job_id": None}, {"job_id": " "}):
                with self.subTest(path=path, body=body):
                    self.assertEqual(self.invoke("post", path, body=body), 2)
        self.http.assert_not_called()

    def test_cancel_a_specific_job(self):
        self.http.side_effect = [response({"ok": True}), response({"error": "already done"}, 409)]
        self.assertEqual(self.invoke("cancel", "mine"), 0)
        self.assertEqual(self.invoke("post", "/api/cancel", body={"job_id": "mine"}), 3)
        self.assertEqual(self.posted(), [{"job_id": "mine"}] * 2)

    def test_license_field_is_rejected_regardless_of_value(self):
        for value in (True, 1, False, None, "true"):
            with self.subTest(value=value):
                self.assertEqual(self.invoke("post", "/api/image-models/setup", body={"confirm_license": value}), 2)
                self.assertIn("confirm_license", self.stderr)
        for command in ("generate", "validate"):
            self.assertEqual(self.invoke(command, body={"prompt": "test", "confirm_license": 1}), 2)
        self.http.assert_not_called()

    def test_ordinary_post(self):
        self.http.side_effect = [response({"ok": True})]
        self.assertEqual(self.invoke("post", "/api/draft", body={"prompt": "test"}), 0)
        self.assertEqual(self.posted(), [{"prompt": "test"}])

    def test_id_precedence(self):
        self.http.side_effect = [response({"job_id": "j"}, 202), response({"job_id": "k"}, 202)]
        body = {"prompt": "test", "client_request_id": "from-file"}
        self.assertEqual(self.invoke("generate", body=body), 0)
        self.assertEqual(self.invoke("generate", "--client-request-id", "from-flag", body=body), 0)
        self.assertEqual([b["client_request_id"] for b in self.posted()], ["from-file", "from-flag"])

    def test_reference_flag_replaces_the_json_list(self):
        self.http.side_effect = [response({"job_id": "j"}, 202), response({"job_id": "k"}, 202)]
        self.assertEqual(self.invoke("generate", "--reference", "/b.png",
                                     body={"prompt": "test", "reference_paths": ["/a.png"]}), 0)
        self.assertEqual(self.invoke("generate", "--kind", "image", "--reference", "/b.png", "--reference", "/c.png",
                                     body={"prompt": "test", "references": ["/a.png"]}), 0)
        video, image = self.posted()
        self.assertEqual(video["reference_paths"], ["/b.png"])
        self.assertEqual(image["references"], ["/b.png", "/c.png"])

    def test_gguf_int8_stream_flag_overrides_the_json(self):
        self.http.side_effect = [response({"job_id": n}, 202) for n in "jkl"] + [response({"valid": True})]
        self.assertEqual(self.invoke("generate", "--gguf-int8-stream", "on", body={"prompt": "test"}), 0)
        self.assertEqual(self.invoke("generate", "--gguf-int8-stream", "off",
                                     body={"prompt": "test", "gguf_int8_stream": True}), 0)
        self.assertEqual(self.invoke("generate", body={"prompt": "test"}), 0)
        self.assertEqual(self.invoke("validate", "--gguf-int8-stream", "on", body={"prompt": "test"}), 0)
        sent = [b.get("gguf_int8_stream") for b in self.posted()]
        self.assertEqual(sent, [True, False, None, True])
        self.assertNotIn("gguf_int8_stream", self.posted()[2])
        self.assertEqual(self.invoke("generate", "--gguf-int8-stream", "yes", body={"prompt": "test"}), 2)

    def test_generate_conditioning_sends_gguf_int8_stream_only_when_given(self):
        caps = {"external_conditioning": {"available": True}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.safetensors"
            path.write_bytes(b"SAFETENSORS")
            for flag, sent in ((["--gguf-int8-stream", "on"], True), (["--gguf-int8-stream", "off"], False), ([], None)):
                self.http.reset_mock()
                self.http.side_effect = [response(caps), response({"job_id": "j", "state": "running"}, 202)]
                self.assertEqual(self.invoke("generate-conditioning", str(path), *flag, "--client-request-id", "c"), 0)
                body = self.http.call_args_list[1].args[0].data
                params = json.loads(body.split(b"application/json\r\n\r\n", 1)[1].split(b"\r\n", 1)[0])
                self.assertEqual(params.get("gguf_int8_stream", None), sent, flag)
                if sent is None:
                    self.assertNotIn("gguf_int8_stream", params)

    def test_upload_sends_one_picture_part(self):
        reply = {"upload_id": "u1", "ref": "upload:u1"}
        self.http.side_effect = [response(reply, 201)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a "cat".png'
            path.write_bytes(b"\x89PNG\r\n\x1a\npicture bytes")
            self.assertEqual(self.invoke("upload", str(path)), 0)
        self.assertEqual(json.loads(self.stdout), reply)
        request = self.http.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertTrue(request.full_url.endswith("/api/uploads"))
        content_type = request.get_header("Content-type")
        self.assertTrue(content_type.startswith("multipart/form-data; boundary=h3capp-"))
        boundary = content_type.split("boundary=", 1)[1].encode()
        self.assertEqual(request.data,
                         b"--" + boundary + b'\r\nContent-Disposition: form-data; name="file"; filename="a \\"cat\\".png"\r\n'
                         b"Content-Type: image/png\r\n\r\n\x89PNG\r\n\x1a\npicture bytes\r\n--" + boundary + b"--\r\n")

    def test_upload_waits_for_the_whole_conversion(self):
        # The app may wait 30 s for the converter and convert for 60 s before
        # it answers: the ordinary request's 60 s is not enough.
        reply = {"upload_id": "u1", "ref": "upload:u1"}
        self.http.side_effect = [response(reply, 201), response(reply, 201)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\npicture bytes")
            self.assertEqual(self.invoke("upload", str(path)), 0)
            self.assertEqual(self.invoke("upload", "--timeout", "300", str(path)), 0)
            self.assertNotEqual(self.invoke("upload", "--timeout", "0", str(path)), 0)
        timeouts = [call.kwargs["timeout"] for call in self.http.call_args_list]
        self.assertEqual(timeouts, [cli.UPLOAD_TIMEOUT, 300])
        self.assertGreaterEqual(cli.UPLOAD_TIMEOUT, 30 + 60 + 30)

    def test_generate_conditioning_sends_the_two_parts(self):
        caps = {"external_conditioning": {"available": True}}
        job = {"job_id": "j1", "state": "running"}
        self.http.side_effect = [response(caps), response(job, 202), response({"api_version": 4})]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.safetensors"
            path.write_bytes(b"SAFETENSORS")
            self.assertEqual(self.invoke("generate-conditioning", str(path), "--size", "square-medium",
                                         "--seconds", "2", "--seed", "7", "--client-request-id", "c1"), 0)
            self.assertEqual(json.loads(self.stdout), job)
            request = self.http.call_args_list[1].args[0]
            self.assertTrue(request.full_url.endswith("/api/generate"))
            boundary = request.get_header("Content-type").split("boundary=", 1)[1].encode()
            params = json.dumps({"kind": "video", "seconds": 2, "size_profile": "square-medium", "seed": 7,
                                 "client_request_id": "c1"}).encode()
            self.assertEqual(request.data,
                             b"--" + boundary + b'\r\nContent-Disposition: form-data; name="params"\r\n'
                             b"Content-Type: application/json\r\n\r\n" + params + b"\r\n--" + boundary +
                             b'\r\nContent-Disposition: form-data; name="positive_conditioning"\r\n'
                             b"Content-Type: application/octet-stream\r\n\r\nSAFETENSORS\r\n--" + boundary + b"--\r\n")
            # An app without the field gets nothing sent.
            self.assertEqual(self.invoke("generate-conditioning", str(path)), 2)
        self.assertEqual(len(self.http.call_args_list), 3)

    def test_generate_conditioning_sends_a_large_seed_as_a_string(self):
        # Up to 2^53 a seed is a JSON number; beyond it the app reads a
        # decimal string, since a JSON number is a double there.
        caps = {"external_conditioning": {"available": True}}
        cases = [(0, 0), (2 ** 53, 2 ** 53), (2 ** 53 + 1, str(2 ** 53 + 1)), (2 ** 63, str(2 ** 63)),
                 (2 ** 64 - 1, str(2 ** 64 - 1))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.safetensors"
            path.write_bytes(b"SAFETENSORS")
            for seed, sent in cases:
                self.http.reset_mock()
                self.http.side_effect = [response(caps), response({"job_id": "j1", "state": "running"}, 202)]
                self.assertEqual(self.invoke("generate-conditioning", str(path), "--seed", str(seed),
                                             "--client-request-id", "c1"), 0)
                body = self.http.call_args_list[1].args[0].data
                start = body.index(b"\r\n\r\n") + 4
                params = json.loads(body[start:body.index(b"\r\n--", start)])
                self.assertEqual(params["seed"], sent, seed)

    def test_generate_conditioning_names_a_pi_h3_adapter(self):
        caps = {"external_conditioning": {"available": True}}
        job = {"job_id": "j2", "state": "running"}
        self.http.side_effect = [response(caps), response(job, 202)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.safetensors"
            path.write_bytes(b"SAFETENSORS")
            self.assertEqual(self.invoke("generate-conditioning", str(path), "--pi-h3", "pi_h3_2step_dwd_adapter",
                                         "--client-request-id", "c2"), 0)
            request = self.http.call_args_list[1].args[0]
            params = json.loads(request.data.split(b"application/json\r\n\r\n", 1)[1].split(b"\r\n", 1)[0])
            self.assertEqual(params, {"kind": "video", "loras": ["pi_h3_2step_dwd_adapter"], "client_request_id": "c2"})

    def test_generate_conditioning_can_stop_at_the_latents(self):
        caps = {"external_conditioning": {"available": True}}
        job = {"job_id": "j3", "kind": "latent", "state": "completed", "result": None}
        latents = io.BytesIO(b"LATENTS")
        latents.status = 200
        self.http.side_effect = [response(caps), response({"job_id": "j3", "state": "running"}, 202),
                                 response(job), latents]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.safetensors"
            path.write_bytes(b"SAFETENSORS")
            out = Path(folder) / "latents.safetensors"
            self.assertEqual(self.invoke("generate-conditioning", str(path), "--latent-out", str(out),
                                         "--client-request-id", "c3"), 0)
            self.assertEqual(out.read_bytes(), b"LATENTS")
            request = self.http.call_args_list[1].args[0]
            params = json.loads(request.data.split(b"application/json\r\n\r\n", 1)[1].split(b"\r\n", 1)[0])
            self.assertEqual(params, {"kind": "video", "output": "latent", "client_request_id": "c3"})
            self.assertTrue(self.http.call_args_list[3].args[0].full_url.endswith("/api/jobs/j3/result"))

    def test_generate_conditioning_can_start_from_latents(self):
        caps = {"external_conditioning": {"available": True}}
        job = {"job_id": "j4", "state": "running"}
        self.http.side_effect = [response(caps), response(job, 202)]
        with tempfile.TemporaryDirectory() as folder:
            rows = Path(folder) / "rows.safetensors"
            rows.write_bytes(b"SAFETENSORS")
            latents = Path(folder) / "latents.safetensors"
            latents.write_bytes(b"LATENTS")
            self.assertEqual(self.invoke("generate-conditioning", str(rows), "--latent", str(latents),
                                         "--denoise", "0.3", "--steps", "8", "--client-request-id", "c4"), 0)
            request = self.http.call_args_list[1].args[0]
            boundary = request.get_header("Content-type").split("boundary=", 1)[1].encode()
            params = json.dumps({"kind": "video", "steps": 8, "denoise": 0.3, "client_request_id": "c4"}).encode()
            self.assertEqual(request.data,
                             b"--" + boundary + b'\r\nContent-Disposition: form-data; name="params"\r\n'
                             b"Content-Type: application/json\r\n\r\n" + params + b"\r\n--" + boundary +
                             b'\r\nContent-Disposition: form-data; name="positive_conditioning"\r\n'
                             b"Content-Type: application/octet-stream\r\n\r\nSAFETENSORS\r\n--" + boundary +
                             b'\r\nContent-Disposition: form-data; name="latent"\r\n'
                             b"Content-Type: application/octet-stream\r\n\r\nLATENTS\r\n--" + boundary + b"--\r\n")
        self.assertEqual(len(self.http.call_args_list), 2)

    def test_generate_conditioning_refuses_denoise_without_latents_and_latents_with_a_size(self):
        caps = {"external_conditioning": {"available": True}}
        self.http.side_effect = [response(caps), response(caps)]
        with tempfile.TemporaryDirectory() as folder:
            rows = Path(folder) / "rows.safetensors"
            rows.write_bytes(b"SAFETENSORS")
            self.assertEqual(self.invoke("generate-conditioning", str(rows), "--denoise", "0.3"), 2)
            self.assertIn("--latent", self.stderr)
            self.assertEqual(self.invoke("generate-conditioning", str(rows), "--latent", str(rows),
                                         "--seconds", "2"), 2)
        # Nothing but the capabilities was asked for.
        self.assertEqual(len(self.http.call_args_list), 2)

    def test_encode_text_writes_the_rows(self):
        caps = {"text_encode": {"available": True}}
        job = {"job_id": "t1", "kind": "text_encode", "state": "completed", "result": None}
        rows = io.BytesIO(b"ROWS")
        rows.status = 200
        self.http.side_effect = [response(caps), response({"job_id": "t1", "state": "running"}, 202),
                                 response(job), rows]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "rows.safetensors"
            self.assertEqual(self.invoke("encode-text", "--prompt", "A cat plays.", "--out", str(out),
                                         "--client-request-id", "t1"), 0)
            self.assertEqual(out.read_bytes(), b"ROWS")
            request = self.http.call_args_list[1].args[0]
            self.assertTrue(request.full_url.endswith("/api/encode/text"))
            self.assertEqual(json.loads(request.data), {"prompt": "A cat plays.", "client_request_id": "t1"})
            self.assertTrue(self.http.call_args_list[3].args[0].full_url.endswith("/api/jobs/t1/result"))
        # Without a prompt, or from an app without the field, nothing is sent.
        self.http.side_effect = [response(caps), response({})]
        self.assertEqual(self.invoke("encode-text"), 2)
        self.assertEqual(self.invoke("encode-text", "--prompt", "x"), 2)
        self.assertEqual(len(self.http.call_args_list), 6)

    def test_decode_latents_sends_the_latent_part(self):
        caps = {"decode": {"available": True}}
        job = {"job_id": "d1", "kind": "decode", "state": "running"}
        self.http.side_effect = [response(caps), response(job, 202), response({"api_version": 4})]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "latents.safetensors"
            path.write_bytes(b"LATENTS")
            self.assertEqual(self.invoke("decode-latents", str(path), "--client-request-id", "d1"), 0)
            self.assertEqual(json.loads(self.stdout), job)
            request = self.http.call_args_list[1].args[0]
            self.assertTrue(request.full_url.endswith("/api/decode"))
            boundary = request.get_header("Content-type").split("boundary=", 1)[1].encode()
            self.assertEqual(request.data,
                             b"--" + boundary + b'\r\nContent-Disposition: form-data; name="params"\r\n'
                             b'Content-Type: application/json\r\n\r\n{"client_request_id": "d1"}\r\n--' + boundary +
                             b'\r\nContent-Disposition: form-data; name="latent"\r\n'
                             b"Content-Type: application/octet-stream\r\n\r\nLATENTS\r\n--" + boundary + b"--\r\n")
            # An app without the field gets nothing sent.
            self.assertEqual(self.invoke("decode-latents", str(path)), 2)
        self.assertEqual(len(self.http.call_args_list), 3)

    def test_delete_upload_takes_the_id_or_the_ref(self):
        empty = io.BytesIO(b"")
        empty.status = 204
        again = io.BytesIO(b"")
        again.status = 204
        self.http.side_effect = [empty, again, response({"error": "gone", "code": "upload_not_found"}, 404)]
        self.assertEqual(self.invoke("delete-upload", "u1"), 0)
        self.assertEqual(self.invoke("delete-upload", "upload:u2"), 0)
        self.assertEqual(self.invoke("delete-upload", "../x"), 2)
        urls = [call.args[0].full_url for call in self.http.call_args_list]
        self.assertTrue(urls[0].endswith("/api/uploads/u1"))
        self.assertTrue(urls[1].endswith("/api/uploads/u2"))
        self.assertTrue(urls[2].endswith("/api/uploads/..%2Fx"))
        self.assertEqual({call.args[0].get_method() for call in self.http.call_args_list}, {"DELETE"})

    def test_token_with_a_second_line_is_refused_without_showing_it(self):
        cli.read_token.side_effect = READ_TOKEN
        with tempfile.NamedTemporaryFile("w", suffix=".token") as f:
            f.write("test-only\nsecond line\n")
            f.flush()
            self.assertEqual(self.invoke("--token-file", f.name, "status"), 2)
        self.assertEqual(self.posted(), [])
        self.assertNotIn("second line", self.stderr)

    def test_unreadable_token_file_is_an_input_error(self):
        cli.read_token.side_effect = READ_TOKEN
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.invoke("--token-file", folder, "status"), 2)
        self.assertNotIn("Traceback", self.stderr)
        self.assertIn("Cannot read the token file", self.stderr)

    def test_wait_deadline_caps_requests_in_flight(self):
        timeouts = []

        def slow(req, timeout):
            timeouts.append(timeout)
            self.now += timeout
            raise TimeoutError("timed out")
        self.http.side_effect = slow
        self.assertEqual(self.invoke("wait", "mine", "--timeout", "1", "--quiet"), 3)
        self.assertEqual(timeouts, [1])
        self.assertIn("without cancelling", self.stderr)
        self.assertEqual(self.posted(), [])

    def test_busy_deadline_shorter_than_poll_interval(self):
        self.http.side_effect = [response({"error": "a generation is already running"}, 409)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "1"), 3)
        self.assertEqual(self.now, 1)
        self.assertEqual(len(self.posted()), 1)

    def test_retry_in_flight_stops_at_the_busy_deadline(self):
        timeouts = []

        def slow(req, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                raise response({"error": "a generation is already running"}, 409)
            self.advance(timeout)
            raise TimeoutError("timed out")

        self.http.side_effect = slow
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "7", "--interval", "5"), 3)
        first, retry = self.posted()
        self.assertEqual(first, retry)
        self.assertEqual(timeouts, [60, 2])
        self.assertEqual(self.now, 7)
        self.assertIn(first["client_request_id"], self.stderr)

    def test_busy_retry_keeps_id_and_waits_for_the_job(self):
        job = {"job_id": "j", "state": "completed", "result": "/example.mp4"}
        self.http.side_effect = [response({"error": "A video is being enlarged. Generate once it's done"}, 409),
                                 response({"job_id": "j"}, 202), response(job)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10", "--wait"), 0)
        first, retry = self.posted()
        self.assertTrue(first["client_request_id"])
        self.assertEqual(first, retry)
        self.assertEqual(json.loads(self.stdout), job)
        self.assertEqual(self.now, 5)

    def test_update_in_progress_is_retried_with_the_same_id(self):
        self.http.side_effect = [response({"error": "getting ready to update"}, 503),
                                 response({"job_id": "j", "state": "running"}, 202)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 0)
        first, retry = self.posted()
        self.assertEqual(first, retry)
        self.assertEqual(self.now, 5)

    def test_update_in_progress_without_wait_busy_fails(self):
        self.http.side_effect = [response({"error": "getting ready to update"}, 503)]
        self.assertEqual(self.invoke("generate", "--prompt", "test"), 2)
        self.assertEqual(len(self.posted()), 1)

    def test_persistent_update_ends_at_the_wait_limit(self):
        self.http.side_effect = [response({"error": "getting ready to update"}, 503) for _ in range(3)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 3)
        self.assertEqual(len(self.posted()), 2)
        self.assertEqual(self.now, 10)
        self.assertIn("nothing was started", self.stderr)

    def test_prompt_helper_holding_the_gpu_is_retried(self):
        # /api/status shows nothing busy: the helper's LLM is outside the app.
        for message in ("H3cApp Prompt Helper's local LLM is using the GPU. Quit the LLM, then start again",
                        "H3cApp Prompt Helper のローカルの LLM が GPU を使っています。LLM を終了してから始めてください"):
            self.now = 0
            self.http.reset_mock()
            self.http.side_effect = [response({"error": message}, 409),
                                     response({"job_id": "j", "state": "running"}, 202)]
            self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 0)
            first, retry = self.posted()
            self.assertEqual(first, retry)

    def test_generation_running_is_retried_even_if_it_just_ended(self):
        # The 409 says a generation runs; no status call is needed to retry.
        self.http.side_effect = [response({"error": "a generation is already running"}, 409),
                                 response({"job_id": "j", "state": "running"}, 202)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 0)
        self.assertEqual(len(self.posted()), 2)
        self.assertEqual([c.args[0].get_method() for c in self.http.call_args_list], ["POST", "POST"])

    def test_no_video_model_is_not_retried(self):
        for code in ("model_not_selected", "model_load_failed"):
            self.now = 0
            self.http.reset_mock()
            self.http.side_effect = [response({"error": "no video model is selected", "code": code}, 409)]
            self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 3)
            self.assertEqual(len(self.posted()), 1)
            self.assertEqual(self.now, 0)

    def test_explicit_409_code_takes_precedence_over_old_busy_text(self):
        for code in ("model_not_selected", "model_load_failed", "unsupported_combination", "future_conflict"):
            with self.subTest(code=code):
                self.now = 0
                self.http.reset_mock()
                self.http.side_effect = [
                    response({"error": "a generation is already running", "code": code}, 409),
                    response({"job_id": "unexpected"}, 202),
                ]
                self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 3)
                self.assertEqual(len(self.posted()), 1)
                self.assertEqual(self.now, 0)

    def test_busy_import_is_retried_in_simplified_chinese(self):
        self.http.side_effect = [response({"error": "正在导入图像…", "code": "busy"}, 409),
                                 response({"job_id": "j", "state": "running"}, 202)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 0)
        first, retry = self.posted()
        self.assertTrue(first["client_request_id"])
        self.assertEqual(first, retry)

    def test_busy_codes_are_retried_whatever_the_text(self):
        for code in ("model_loading", "busy", "generation_running"):
            self.now = 0
            self.http.reset_mock()
            self.http.side_effect = [response({"error": "something new", "code": code}, 409),
                                     response({"job_id": "j", "state": "running"}, 202)]
            self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 0)
            first, retry = self.posted()
            self.assertEqual(first, retry)

    def test_conflict_while_another_job_runs_is_not_retried(self):
        # The status would say busy; the 409 itself says the request is wrong.
        message = "client_request_id same was already used for a different request (job j)"
        self.http.side_effect = [response({"error": message}, 409)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--client-request-id", "same",
                                     "--wait-busy", "10"), 3)
        self.assertEqual(len(self.posted()), 1)
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(self.now, 0)

    def test_conflict_without_work_does_not_retry(self):
        self.http.side_effect = [response({"error": "conflict"}, 409)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 3)
        self.assertEqual(len(self.posted()), 1)
        self.assertEqual(self.now, 0)

    def test_wait_timeout_never_cancels(self):
        self.http.side_effect = [response({"state": "running"})]
        self.assertEqual(self.invoke("wait", "mine", "--timeout", "1", "--quiet"), 3)
        self.assertEqual(self.now, 1)
        self.assertEqual(self.posted(), [])

    def test_invalid_wait_options(self):
        for option, value in (("--interval", "0"), ("--timeout", "-1"), ("--wait-busy", "nan")):
            self.assertEqual(self.invoke("generate", "--prompt", "test", option, value), 2)
        self.http.assert_not_called()

    def test_validation_preserves_report(self):
        for valid, code in ((False, 2), (True, 0)):
            report = {"valid": valid, "problems": [] if valid else ["invalid size"]}
            self.http.side_effect = [response(report)]
            self.assertEqual(self.invoke("validate", "--prompt", "test"), code)
            self.assertEqual(json.loads(self.stdout), report)

    def test_transport_timeout_shows_request_id_without_resubmitting(self):
        self.http.side_effect = TimeoutError("timed out")
        self.assertEqual(self.invoke("generate", "--prompt", "test"), 4)
        request, = self.posted()
        self.assertIn(request["client_request_id"], self.stderr)
        self.assertNotIn("Traceback", self.stderr)

    def test_timeout_while_reading_error_body(self):
        error = response({}, 409)
        self.http.side_effect = [error]
        with patch.object(error, "read", side_effect=TimeoutError("timed out")):
            self.assertEqual(self.invoke("status"), 4)

    def test_token_change_while_waiting_points_to_wait_not_generate(self):
        self.http.side_effect = [response({"job_id": "j", "state": "running"}, 202),
                                 response({"error": "unauthorized"}, 401)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait", "--quiet"), 5)
        self.assertEqual(len(self.posted()), 1)
        self.assertIn("wait j", self.stderr)
        self.assertIn("do not generate again", self.stderr)

    def test_token_change_seen_by_the_progress_check(self):
        # The job poll passes, the progress check is refused, and the wait
        # limit would come next: the answer is still exit 5 and wait.
        self.http.side_effect = [response({"job_id": "j", "state": "running"}),
                                 response({"error": "unauthorized"}, 401)]
        self.assertEqual(self.invoke("wait", "j", "--timeout", "1"), 5)
        self.assertIn("wait j", self.stderr)
        self.assertEqual(self.posted(), [])

    def test_token_refused_on_generate_names_the_request_id(self):
        self.http.side_effect = [response({"error": "unauthorized"}, 401)]
        self.assertEqual(self.invoke("generate", "--prompt", "test", "--wait-busy", "10"), 5)
        request, = self.posted()
        self.assertIn(request["client_request_id"], self.stderr)
        self.assertIn("nothing was started", self.stderr)

    def test_unreachable_and_unauthorized(self):
        self.http.side_effect = [urllib.error.URLError("connection refused"), response({"error": "denied"}, 401)]
        self.assertEqual(self.invoke("status"), 4)
        self.assertEqual(self.invoke("status"), 5)


if __name__ == "__main__":
    unittest.main()
