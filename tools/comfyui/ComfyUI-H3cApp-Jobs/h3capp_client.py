"""H3cApp's local API, as the ComfyUI nodes use it (issue #19, phases 1a, 1b and 2).

Standard library only. ComfyUI's CONDITIONING for MiniMax H3 is checked and
written as the safetensors H3cApp takes (GET /api/capabilities,
"external_conditioning"), sent once to POST /api/generate as
multipart/form-data, and the job is followed with GET /api/jobs/{id} until
its MP4 is saved. Phase 2: a generation can stop at its latents, given
back as ComfyUI's MiniMax H3 audio-video latent, and such latents are sent
to POST /api/decode. Torch is only touched through the tensors ComfyUI hands
over; nothing here imports it unless ComfyUI gave a torch tensor.
"""
import hashlib
import json
import os
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

FORMAT_VERSION = "1"
TARGET_SPACE = "minimax-h3-text-5120-pre-refiner"
# What ComfyUI's MiniMax H3 text encoder gives: Qwen3-VL-32B's hidden state
# after layer 50, before the final norm (the same rows H3cApp's own encoder
# makes). The node cannot tell from the tensor; see the README.
SOURCE_PROFILE = "qwen3-vl-32b-l50-pre-final-norm"
WIDTH = 5120
DEFAULT_URL = "http://127.0.0.1:8420"
TOKEN_FILE = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")

# The extras of a MiniMax H3 conditioning that carry nothing for H3cApp
# when they hold their plain values; anything else is refused by name.
_PLAIN_EXTRAS = {"pooled_output", "minimax_token_tags", "attention_mask"}


class H3cAppError(Exception):
    """A refusal with H3cApp's machine-readable code where it gave one."""

    def __init__(self, message, code=None, status=None):
        super().__init__(message)
        self.code = code
        self.status = status


# ---------------------------------------------------------------------------
# CONDITIONING -> rows


def _tensor_list(value):
    """A tensor (torch or anything with tolist) as nested Python lists."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, "tolist") else value


def _shape(value):
    shape = getattr(value, "shape", None)
    if shape is not None:
        return tuple(int(x) for x in shape)
    dims, cursor = [], value
    while isinstance(cursor, (list, tuple)):
        dims.append(len(cursor))
        cursor = cursor[0] if cursor else None
    return tuple(dims)


def _bf16_bytes_from_floats(values):
    """Float32 values as BF16, round to nearest even (as torch's .to(bfloat16))."""
    out = bytearray(2 * len(values))
    pack, unpack = struct.pack, struct.unpack
    for i, v in enumerate(values):
        bits = unpack("<I", pack("<f", v))[0]
        if (bits & 0x7F800000) == 0x7F800000:
            raise H3cAppError("the conditioning has a value that is not finite", "invalid_conditioning")
        bits += 0x7FFF + ((bits >> 16) & 1)
        out[2 * i:2 * i + 2] = pack("<H", (bits >> 16) & 0xFFFF)
    return bytes(out)


def _bf16_bytes(cond):
    """The [rows, WIDTH] BF16 bytes of a [1, rows, WIDTH] tensor."""
    torch_like = hasattr(cond, "to") and hasattr(cond, "dtype")
    if torch_like:
        import torch  # only when ComfyUI gave a torch tensor; it is there then

        t = cond.detach().to("cpu")[0]
        if not torch.isfinite(t.float()).all():
            raise H3cAppError("the conditioning has a value that is not finite", "invalid_conditioning")
        # Same rounding as the engine's own BF16 rows; little endian.
        return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
    rows = _tensor_list(cond)[0]
    return _bf16_bytes_from_floats([float(x) for row in rows for x in row])


def _plain_ones(value, count, name):
    items = _tensor_list(value)
    while isinstance(items, list) and len(items) == 1 and isinstance(items[0], list):
        items = items[0]
    if not isinstance(items, list) or len(items) != count:
        raise H3cAppError(f"{name} does not have one value per row ({count})", "invalid_conditioning")
    return items


def conditioning_rows(conditioning, max_rows=2048):
    """(BF16 bytes, row count) of ComfyUI's CONDITIONING for MiniMax H3.

    Taken: exactly one entry, batch 1, [1, rows, 5120], text only (every
    minimax_token_tags value 1), no attention mask hiding rows, nothing that
    limits it to an area, a time range or a strength, no hooks and no
    reference latents. Refused with the reason otherwise; nothing is changed
    or dropped to make it fit."""
    if not isinstance(conditioning, (list, tuple)) or len(conditioning) != 1:
        count = len(conditioning) if isinstance(conditioning, (list, tuple)) else "no"
        raise H3cAppError(f"one conditioning is taken; this has {count} entries (combine or concat "
                          "conditionings before this node is not supported)", "invalid_conditioning")
    entry = conditioning[0]
    if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not isinstance(entry[1], dict):
        raise H3cAppError("the conditioning is not ComfyUI's [tensor, dict] pair", "invalid_conditioning")
    cond, extras = entry
    shape = _shape(cond)
    if len(shape) != 3 or shape[0] != 1 or shape[2] != WIDTH:
        raise H3cAppError(f"the conditioning is {list(shape)}; MiniMax H3's text is [1, rows, {WIDTH}] "
                          "(batch 1)", "invalid_conditioning")
    rows = shape[1]
    if not 1 <= rows <= max_rows:
        raise H3cAppError(f"the conditioning has {rows} rows; 1 to {max_rows} are taken", "invalid_conditioning")
    for key in sorted(extras):
        value = extras[key]
        if key == "pooled_output":
            if value is not None:
                raise H3cAppError("pooled_output is not used by MiniMax H3; this conditioning has one",
                                  "invalid_conditioning")
        elif key == "minimax_token_tags":
            if value is None:
                continue
            tags = _plain_ones(value, rows, "minimax_token_tags")
            if any(int(t) != 1 for t in tags):
                raise H3cAppError("the conditioning holds pictures or video (minimax_token_tags other than 1); "
                                  "only text is taken", "invalid_conditioning")
        elif key == "attention_mask":
            if value is None:
                continue
            mask = _plain_ones(value, rows, "attention_mask")
            if any(int(m) != 1 for m in mask):
                raise H3cAppError("the conditioning's attention_mask hides rows; send the rows to use only",
                                  "invalid_conditioning")
        elif value is None:
            continue
        else:
            raise H3cAppError(f"the conditioning has \"{key}\" (an area, mask, time range, strength, hook or "
                              "reference); H3cApp takes plain text conditioning only", "invalid_conditioning")
    if "minimax_token_tags" not in extras:
        raise H3cAppError("the conditioning has no minimax_token_tags: it does not come from ComfyUI's "
                          "MiniMax H3 text encoder", "invalid_conditioning")
    return _bf16_bytes(cond), rows


# ---------------------------------------------------------------------------
# rows -> safetensors


def pack_rows(bf16, rows, source_profile=SOURCE_PROFILE):
    """The safetensors H3cApp takes: `embedding` BF16 [rows, 5120], `tags`
    U8 [rows] all 1, and the four metadata strings."""
    if len(bf16) != rows * WIDTH * 2:
        raise H3cAppError("the rows are not rows x 5120 BF16 values", "invalid_conditioning")
    size = len(bf16)
    header = {
        "__metadata__": {"format_version": FORMAT_VERSION, "target_space": TARGET_SPACE,
                         "source_profile": source_profile, "modality": "text"},
        "embedding": {"dtype": "BF16", "shape": [rows, WIDTH], "data_offsets": [0, size]},
        "tags": {"dtype": "U8", "shape": [rows], "data_offsets": [size, size + rows]},
    }
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + bf16 + b"\x01" * rows


def rows_digest(bf16, rows, source_profile=SOURCE_PROFILE):
    """The digest H3cApp reports for these rows (sha256 in the job's
    external_conditioning; h3_text_rows_digest): the source, the row count,
    the width, the BF16 values and the tags."""
    digest = hashlib.sha256(b"h3-external-text-rows\0v1\0")
    source = source_profile.encode("ascii")
    digest.update(struct.pack("<QQQ", len(source), rows, WIDTH))
    digest.update(source)
    digest.update(bf16)
    digest.update(b"\x01" * rows)
    return digest.hexdigest()


def unpack_rows(blob, max_rows=2048):
    """(BF16 bytes, row count, source_profile) of a rows file as H3cApp
    writes it (POST /api/encode/text): checked, never trimmed to fit."""
    def refuse(why):
        return H3cAppError(f"H3cApp sent a rows file that is not as described: {why}", "invalid_conditioning")
    if len(blob) < 8:
        raise refuse("too short")
    n = struct.unpack("<Q", blob[:8])[0]
    if n > len(blob) - 8 or n > 1 << 20:
        raise refuse("its header is cut short")
    try:
        header = json.loads(blob[8:8 + n])
    except ValueError:
        raise refuse("its header is not JSON") from None
    meta = header.get("__metadata__") or {}
    if (meta.get("format_version"), meta.get("target_space"), meta.get("modality")) != (FORMAT_VERSION, TARGET_SPACE, "text"):
        raise refuse(f"another format ({meta})")
    source = meta.get("source_profile")
    if source != SOURCE_PROFILE:
        raise refuse(f"source_profile {source!r}")
    if set(header) != {"__metadata__", "embedding", "tags"}:
        raise refuse(f"tensors {sorted(k for k in header if k != '__metadata__')}")
    data = blob[8 + n:]
    emb, tags = header["embedding"], header["tags"]
    if emb.get("dtype") != "BF16" or len(emb.get("shape", [])) != 2 or emb["shape"][1] != WIDTH:
        raise refuse(f"embedding {emb.get('dtype')} {emb.get('shape')}")
    rows = emb["shape"][0]
    if not 1 <= rows <= max_rows:
        raise refuse(f"{rows} rows")
    a, b = emb.get("data_offsets", [0, 0])
    c, d = tags.get("data_offsets", [0, 0])
    if (a, b) != (0, rows * WIDTH * 2) or (c, d) != (b, b + rows) or len(data) != d:
        raise refuse("the tensors' bytes do not match their shapes")
    if tags.get("dtype") != "U8" or tags.get("shape") != [rows] or data[c:d] != b"\x01" * rows:
        raise refuse("tags that are not all 1 (text only)")
    return data[a:b], rows, source


# ---------------------------------------------------------------------------
# Latents (phase 2): ComfyUI's MiniMax H3 audio-video LATENT <-> the
# safetensors H3cApp gives and takes (GET /api/capabilities, "decode").

LATENT_FORMAT_VERSION = "1"
LATENT_SPACE = "minimax-h3-av-normalized"
LATENT_FAMILY = "minimax-h3"
MAX_FRAMES = 362
MAX_PIXELS = 768 * 1344
# The largest latents file: 362 frames at 768 x 1344 (h3_av_latents_max_file_size).
MAX_LATENT_FILE = 41_636_616 + (64 << 10)


def frames_for_latent_t(latent_t):
    """The frame count (17k + 5) whose video latent has `latent_t` frames
    (5k + 2), or None."""
    if latent_t < 7 or (latent_t - 2) % 5:
        return None
    return (latent_t - 2) // 5 * 17 + 5


def audio_latent_t(frames):
    """The audio latent's length for `frames` frames: frames x 5 / 3, rounded
    (never a tie for 17k + 5 frames)."""
    return (frames * 5 + 1) // 3


def check_latent_shape(latent_t, latent_h, latent_w, audio_t):
    """(frames, width, height) of latents of this shape, or the reason they
    are not H3's."""
    frames = frames_for_latent_t(latent_t)
    if frames is None or frames > MAX_FRAMES:
        raise H3cAppError(f"the video latent has {latent_t} frames; MiniMax H3's have 5k + 2, from 7 to "
                          f"{(MAX_FRAMES - 5) // 17 * 5 + 2} (22 to {MAX_FRAMES} frames)", "invalid_latents")
    width, height = latent_w * 16, latent_h * 16
    if latent_w < 2 or latent_h < 2 or latent_w % 2 or latent_h % 2 or width * height > MAX_PIXELS:
        raise H3cAppError(f"the video latent is {latent_h} x {latent_w} ({width}x{height}); H3cApp decodes "
                          "even sizes within 768 x 1344", "invalid_latents")
    if audio_t != audio_latent_t(frames):
        raise H3cAppError(f"the audio latent has {audio_t} frames; {frames} frames have {audio_latent_t(frames)}",
                          "invalid_latents")
    return frames, width, height


def _f32_bytes(tensor, name):
    """Little-endian float32 bytes of a torch tensor or nested lists, all finite."""
    if hasattr(tensor, "detach") and hasattr(tensor, "dtype"):
        import torch  # only when ComfyUI gave a torch tensor

        t = tensor.detach().to("cpu", torch.float32).contiguous()
        if not torch.isfinite(t).all():
            raise H3cAppError(f"the {name} has a value that is not finite", "invalid_latents")
        return t.numpy().astype("<f4").tobytes()
    flat = []

    def walk(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        else:
            flat.append(float(value))
    walk(_tensor_list(tensor))
    if any(v != v or v in (float("inf"), float("-inf")) for v in flat):
        raise H3cAppError(f"the {name} has a value that is not finite", "invalid_latents")
    return struct.pack(f"<{len(flat)}f", *flat)


def latent_arrays(latent):
    """(video bytes, audio bytes, (T, H, W, A)) of ComfyUI's MiniMax H3
    audio-video LATENT: {"samples": NestedTensor((video [1, 24, T, H, W],
    audio [1, 32, 2, A]))}. Batch 1, float32 little-endian; a video-only or
    noise-masked latent is refused with the reason."""
    if not isinstance(latent, dict) or "samples" not in latent:
        raise H3cAppError("this is not ComfyUI's LATENT (a dict with \"samples\")", "invalid_latents")
    if latent.get("noise_mask") is not None:
        raise H3cAppError("the latent has a noise mask; H3cApp decodes whole latents only", "invalid_latents")
    tensors = getattr(latent["samples"], "tensors", None)
    if not isinstance(tensors, (list, tuple)) or len(tensors) != 2:
        raise H3cAppError("the latent is not MiniMax H3's audio-video latent (video and audio, as Empty MiniMax H3 "
                          "AV Latent or a sampler with MiniMax H3 gives it)", "invalid_latents")
    video, audio = tensors
    vs, as_ = _shape(video), _shape(audio)
    if len(vs) != 5 or vs[0] != 1 or vs[1] != 24:
        raise H3cAppError(f"the video latent is {list(vs)}; MiniMax H3's is [1, 24, T, H, W] (batch 1)",
                          "invalid_latents")
    if len(as_) != 4 or as_[0] != 1 or as_[1] != 32 or as_[2] != 2:
        raise H3cAppError(f"the audio latent is {list(as_)}; MiniMax H3's is [1, 32, 2, A] (batch 1)",
                          "invalid_latents")
    dims = (vs[2], vs[3], vs[4], as_[3])
    check_latent_shape(*dims)
    return _f32_bytes(video, "video latent"), _f32_bytes(audio, "audio latent"), dims


def pack_latents(video, audio, dims):
    """The safetensors H3cApp takes (POST /api/decode): video_latent F32
    [24, T, H, W], audio_latent F32 [32, 2, A] and the seven metadata strings."""
    latent_t, latent_h, latent_w, audio_t = dims
    frames, width, height = check_latent_shape(*dims)
    if len(video) != 24 * latent_t * latent_h * latent_w * 4 or len(audio) != 64 * audio_t * 4:
        raise H3cAppError("the latents' bytes do not match their shape", "invalid_latents")
    header = {
        "__metadata__": {"format_version": LATENT_FORMAT_VERSION, "latent_space": LATENT_SPACE,
                         "model_family": LATENT_FAMILY, "frames": str(frames), "fps": "24",
                         "width": str(width), "height": str(height)},
        "video_latent": {"dtype": "F32", "shape": [24, latent_t, latent_h, latent_w],
                         "data_offsets": [0, len(video)]},
        "audio_latent": {"dtype": "F32", "shape": [32, 2, audio_t],
                         "data_offsets": [len(video), len(video) + len(audio)]},
    }
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + video + audio


def latents_digest(video, audio, dims):
    """The digest H3cApp reports for these latents (h3_av_latents_digest):
    the shape, the frame count and the float32 values."""
    latent_t, latent_h, latent_w, audio_t = dims
    frames = frames_for_latent_t(latent_t) or 0
    digest = hashlib.sha256(b"h3-av-latents\0v1\0")
    digest.update(struct.pack("<QQQQQ", latent_t, latent_h, latent_w, audio_t, frames))
    digest.update(video)
    digest.update(audio)
    return digest.hexdigest()


def unpack_latents(blob):
    """(video bytes, audio bytes, (T, H, W, A)) of a latents file as H3cApp
    writes it ("output": "latent"): checked, never trimmed to fit."""
    def refuse(why):
        return H3cAppError(f"H3cApp sent a latents file that is not as described: {why}", "invalid_latents")
    if len(blob) < 8:
        raise refuse("too short")
    n = struct.unpack("<Q", blob[:8])[0]
    if n > len(blob) - 8 or n > 64 << 10:
        raise refuse("its header is cut short")
    try:
        header = json.loads(blob[8:8 + n])
    except ValueError:
        raise refuse("its header is not JSON") from None
    meta = header.get("__metadata__") or {}
    if (meta.get("format_version"), meta.get("latent_space"), meta.get("model_family"), meta.get("fps")) != \
            (LATENT_FORMAT_VERSION, LATENT_SPACE, LATENT_FAMILY, "24"):
        raise refuse(f"another format ({meta})")
    if set(header) != {"__metadata__", "video_latent", "audio_latent"}:
        raise refuse(f"tensors {sorted(k for k in header if k != '__metadata__')}")
    video, audio = header["video_latent"], header["audio_latent"]
    vs, as_ = video.get("shape", []), audio.get("shape", [])
    if video.get("dtype") != "F32" or len(vs) != 4 or vs[0] != 24:
        raise refuse(f"video_latent {video.get('dtype')} {vs}")
    if audio.get("dtype") != "F32" or len(as_) != 3 or as_[:2] != [32, 2]:
        raise refuse(f"audio_latent {audio.get('dtype')} {as_}")
    dims = (vs[1], vs[2], vs[3], as_[2])
    frames, width, height = check_latent_shape(*dims)
    if (meta.get("frames"), meta.get("width"), meta.get("height")) != (str(frames), str(width), str(height)):
        raise refuse(f"metadata {meta} for a {width}x{height}, {frames}-frame latent")
    data = blob[8 + n:]
    vb, ab = 24 * dims[0] * dims[1] * dims[2] * 4, 64 * dims[3] * 4
    if video.get("data_offsets") != [0, vb] or audio.get("data_offsets") != [vb, vb + ab] or len(data) != vb + ab:
        raise refuse("the tensors' bytes do not match their shapes")
    return data[:vb], data[vb:], dims


# ---------------------------------------------------------------------------
# HTTP


def read_token(token="", base_url=None):
    """The token given, H3CAPP_TOKEN, or - only when base_url is this Mac - the
    token file of H3cApp on this Mac. A workflow that names another machine
    never gets this Mac's token sent to it."""
    token = (token or "").strip() or os.environ.get("H3CAPP_TOKEN", "").strip()
    if token:
        return token
    if not is_local(base_url):
        raise H3cAppError("no API token for another machine", "no_token")
    try:
        with open(TOKEN_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        raise H3cAppError("no API token: H3cApp on this Mac has not made one (its local API is off), or give "
                          "the token (H3cApp's General Settings > API)", "no_token") from None


def multipart(params, safetensors, part="positive_conditioning", more=()):
    """(body, content type) with the parts `params` and `part`
    (positive_conditioning, or latent for POST /api/decode), then the
    (name, safetensors) parts of `more` (latent, to regenerate from)."""
    files = [(part, safetensors)] + list(more)
    boundary = "h3capp-" + uuid.uuid4().hex
    while any(boundary.encode() in data for _, data in files):
        boundary = "h3capp-" + uuid.uuid4().hex
    b = boundary.encode()
    pieces = [
        b"--" + b + b"\r\n",
        b'Content-Disposition: form-data; name="params"\r\n',
        b"Content-Type: application/json\r\n\r\n",
        json.dumps(params, separators=(",", ":")).encode("utf-8"), b"\r\n",
    ]
    for name, data in files:
        pieces += [
            b"--" + b + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"; filename="{name}.safetensors"\r\n'.encode("ascii"),
            b"Content-Type: application/octet-stream\r\n\r\n",
            data, b"\r\n",
        ]
    pieces.append(b"--" + b + b"--\r\n")
    return b"".join(pieces), "multipart/form-data; boundary=" + boundary


def is_local(base_url):
    """Whether base_url names this machine (H3cApp's files are then here too)."""
    host = urllib.parse.urlsplit(base_url or DEFAULT_URL).hostname or ""
    return host in ("127.0.0.1", "localhost", "::1")


def _unreachable(base_url):
    # Plain words: ComfyUI's window calls an error with "Connection refused"
    # or "urlopen" in it a network error of ComfyUI's own.
    return H3cAppError(f"H3cApp is not running at {base_url}, or its local API is off: start H3cApp and turn "
                       "the local API on (H3cApp's General Settings > API)", "unreachable")


def _answers(base_url, timeout=5):
    """Whether anything answers HTTP at base_url (any status counts)."""
    try:
        with urllib.request.urlopen(base_url + "/api/capabilities", timeout=timeout):
            return True
    except urllib.error.HTTPError as e:
        e.close()
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


class H3cAppClient:
    def __init__(self, base_url=DEFAULT_URL, token="", timeout=30):
        self.base_url = (base_url or DEFAULT_URL).rstrip("/")
        try:
            self.token = read_token(token, self.base_url)
        except H3cAppError:
            # H3cApp removes its token file when it quits: say that it is
            # not running rather than that a token is missing.
            if not _answers(self.base_url):
                raise _unreachable(self.base_url) from None
            if not is_local(self.base_url):
                raise H3cAppError(f"no API token for H3cApp at {self.base_url}: give its token (H3cApp's General "
                                  "Settings > API, with access from other devices on) in api_token or "
                                  "H3CAPP_TOKEN", "no_token") from None
            raise
        self.timeout = timeout

    def request(self, method, path, body=None, content_type=None, timeout=None):
        headers = {"Authorization": "Bearer " + self.token, "Accept": "application/json"}
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            headers["Content-Type"] = content_type or "application/json"
            headers["Content-Length"] = str(len(data))
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as e:
            with e:
                try:
                    answer = json.loads(e.read() or b"{}")
                except ValueError:
                    answer = {}
            return e.code, answer
        except (urllib.error.URLError, OSError):
            raise _unreachable(self.base_url) from None

    def capabilities(self):
        status, answer = self.request("GET", "/api/capabilities")
        if status == 401:
            raise H3cAppError("H3cApp did not accept the API token (401). Leave api_token empty to use the token "
                              "of H3cApp on this Mac, or copy it from H3cApp's General Settings > API",
                              answer.get("code") or "unauthorized", status)
        if status != 200:
            raise H3cAppError(f"GET /api/capabilities gave {status}: {answer.get('error', answer)}",
                              answer.get("code"), status)
        return answer

    def check_external(self, rows, size, params):
        """The capabilities' external_conditioning, refused here with the
        reason when this H3cApp would refuse the request anyway."""
        caps = self.capabilities().get("external_conditioning")
        if not isinstance(caps, dict):
            raise H3cAppError("this H3cApp does not take external conditioning; update it", "unsupported_version")
        fmt = caps.get("format", {})
        meta = fmt.get("metadata", {})
        if FORMAT_VERSION not in meta.get("format_version", []) or TARGET_SPACE not in meta.get("target_space", []):
            raise H3cAppError("this H3cApp takes another conditioning format; update the node or H3cApp",
                              "unsupported_version")
        if SOURCE_PROFILE not in meta.get("source_profile", []):
            raise H3cAppError(f"this H3cApp does not take {SOURCE_PROFILE} rows", "unsupported_version")
        if not caps.get("available"):
            raise H3cAppError("H3cApp's active video model does not take external conditioning (plain "
                              "MiniMax-H3 only); choose it in H3cApp", "unsupported_model")
        low, high = fmt.get("rows", [1, 2048])
        if not low <= rows <= high:
            raise H3cAppError(f"{rows} rows; this H3cApp takes {low} to {high}", "invalid_conditioning")
        limit = caps.get("parts", {}).get("positive_conditioning", {}).get("max_bytes")
        if limit and size > limit:
            raise H3cAppError(f"the conditioning is {size} bytes; this H3cApp takes at most {limit}",
                              "part_too_large")
        lora = (params.get("loras") or [None])[0]
        if lora is not None:
            loras = caps.get("loras")
            if not isinstance(loras, dict) or not loras.get("pi_h3_only"):
                raise H3cAppError("this H3cApp takes no pi-H3 adapter with external conditioning; update it",
                                  "unsupported_version")
            adapters = caps.get("params", {}).get("loras", {}).get("adapters")
            if isinstance(adapters, list) and lora not in adapters:
                listed = ", ".join(adapters) if adapters else "none"
                raise H3cAppError(f"H3cApp has no pi-H3 adapter named {lora} (registered: {listed})", "unknown_lora")
        for key, value in params.items():
            if key == "loras":
                continue
            spec = caps.get("params", {}).get(key)
            if spec is None:
                raise H3cAppError(f"this H3cApp does not take \"{key}\" with external conditioning",
                                  "unknown_param")
            if isinstance(value, int) and "min" in spec and "max" in spec and isinstance(spec["max"], int):
                if not spec["min"] <= value <= spec["max"]:
                    raise H3cAppError(f"\"{key}\" must be {spec['min']} to {spec['max']}", "invalid_params")
            if "values" in spec and value not in spec["values"]:
                raise H3cAppError(f"\"{key}\" must be one of {spec['values']}", "invalid_params")
        return caps

    def check_regenerate(self, size):
        """The capabilities' "latent" part and "denoise", refused here when
        this H3cApp cannot regenerate from latents or would refuse these."""
        caps = self.capabilities().get("external_conditioning") or {}
        part = (caps.get("parts") or {}).get("latent")
        if not isinstance(part, dict) or "denoise" not in (caps.get("params") or {}):
            raise H3cAppError("this H3cApp cannot regenerate from latents (a \"latent\" part and \"denoise\"); "
                              "update it", "unsupported_version")
        limit = part.get("max_bytes")
        if limit and size > limit:
            raise H3cAppError(f"the latents are {size} bytes; this H3cApp takes at most {limit}", "part_too_large")
        return caps

    def generate(self, params, safetensors, latent=None):
        body, content_type = multipart(params, safetensors, more=[("latent", latent)] if latent is not None else ())
        status, answer = self.request("POST", "/api/generate", body, content_type, timeout=max(self.timeout, 150))
        if status in (200, 202) and answer.get("job_id"):
            return answer
        hint = ""
        if answer.get("code") == "host_not_allowed":
            hint = (" - through an SSH tunnel, forward the same port number as H3cApp's: "
                    "ssh -L 8420:127.0.0.1:8420 <user>@<mac>, server_url http://127.0.0.1:8420")
        raise H3cAppError(f"H3cApp refused the generation ({status} {answer.get('code', '')}): "
                          f"{answer.get('error', answer)}{hint}", answer.get("code"), status)

    def check_latent_output(self):
        """The capabilities' "decode" format, refused here when this H3cApp
        cannot stop at the latents."""
        caps = self.capabilities()
        output = ((caps.get("external_conditioning") or {}).get("params") or {}).get("output") or {}
        if "latent" not in output.get("values", []):
            raise H3cAppError("this H3cApp cannot stop at the latents (\"output\": \"latent\"); update it",
                              "unsupported_version")
        return caps

    def check_decode(self, size):
        """The capabilities' "decode", refused here with the reason when this
        H3cApp would refuse the latents anyway."""
        caps = self.capabilities().get("decode")
        if not isinstance(caps, dict):
            raise H3cAppError("this H3cApp cannot decode latents (POST /api/decode); update it", "unsupported_version")
        meta = (caps.get("format") or {}).get("metadata") or {}
        if LATENT_FORMAT_VERSION not in meta.get("format_version", []) or LATENT_SPACE not in meta.get("latent_space", []) \
                or LATENT_FAMILY not in meta.get("model_family", []):
            raise H3cAppError("this H3cApp takes another latents format; update the node or H3cApp",
                              "unsupported_version")
        if not caps.get("available"):
            raise H3cAppError("H3cApp's active video model cannot decode MiniMax H3 latents (plain MiniMax-H3 only); "
                              "choose it in H3cApp", "unsupported_model")
        limit = ((caps.get("parts") or {}).get("latent") or {}).get("max_bytes")
        if limit and size > limit:
            raise H3cAppError(f"the latents are {size} bytes; this H3cApp takes at most {limit}", "part_too_large")
        return caps

    def decode(self, params, latents):
        """POST /api/decode: the accepted job."""
        body, content_type = multipart(params, latents, part="latent")
        status, answer = self.request("POST", "/api/decode", body, content_type, timeout=max(self.timeout, 150))
        if status in (200, 202) and answer.get("job_id"):
            return answer
        raise H3cAppError(f"H3cApp refused to decode the latents ({status} {answer.get('code', '')}): "
                          f"{answer.get('error', answer)}", answer.get("code"), status)

    def check_encode_video(self, size):
        """The capabilities' "encode_video" (POST /api/encode/video), refused
        here with the reason when this H3cApp would refuse the frames anyway."""
        caps = self.capabilities().get("encode_video")
        if not isinstance(caps, dict):
            raise H3cAppError("this H3cApp cannot encode pictures into latents (POST /api/encode/video); update it",
                              "unsupported_version")
        meta = (caps.get("format") or {}).get("metadata") or {}
        if LATENT_FORMAT_VERSION not in meta.get("format_version", []) or LATENT_SPACE not in meta.get("latent_space", []) \
                or LATENT_FAMILY not in meta.get("model_family", []):
            raise H3cAppError("this H3cApp gives another latents format; update the node or H3cApp",
                              "unsupported_version")
        if not caps.get("available"):
            raise H3cAppError("H3cApp's active video model cannot encode into MiniMax H3 latents (plain MiniMax-H3 "
                              "only); choose it in H3cApp", "unsupported_model")
        limit = ((caps.get("parts") or {}).get("frames") or {}).get("max_bytes")
        if limit and size > limit:
            raise H3cAppError(f"the frames are {size} bytes; this H3cApp takes at most {limit}", "part_too_large")
        return caps

    def encode_video(self, params, frames):
        """POST /api/encode/video with a "frames" part: the accepted job."""
        body, content_type = multipart(params, frames, part="frames")
        status, answer = self.request("POST", "/api/encode/video", body, content_type, timeout=max(self.timeout, 600))
        if status in (200, 202) and answer.get("job_id"):
            return answer
        raise H3cAppError(f"H3cApp refused to encode the frames ({status} {answer.get('code', '')}): "
                          f"{answer.get('error', answer)}", answer.get("code"), status)

    def encode_text(self, prompt, client_request_id=""):
        """POST /api/encode/text: the accepted job."""
        caps = self.capabilities().get("text_encode")
        if not isinstance(caps, dict):
            raise H3cAppError("this H3cApp cannot encode a prompt alone (POST /api/encode/text); update it",
                              "unsupported_version")
        if SOURCE_PROFILE != (caps.get("gives") or {}).get("metadata", {}).get("source_profile"):
            raise H3cAppError("this H3cApp gives other rows than this node takes; update the node or H3cApp",
                              "unsupported_version")
        if not caps.get("available"):
            raise H3cAppError("H3cApp's active video model cannot encode a prompt (plain MiniMax-H3 with its "
                              "text encoder only); choose it in H3cApp", "unsupported_model")
        body = {"prompt": prompt}
        if client_request_id:
            body["client_request_id"] = client_request_id
        status, answer = self.request("POST", "/api/encode/text", body)
        if status in (200, 202) and answer.get("job_id"):
            return answer
        raise H3cAppError(f"H3cApp refused to encode the prompt ({status} {answer.get('code', '')}): "
                          f"{answer.get('error', answer)}", answer.get("code"), status)

    def result_bytes(self, job_id, limit=64 << 20):
        """GET /api/jobs/{id}/result held in memory (a rows file, at most `limit` bytes)."""
        req = urllib.request.Request(f"{self.base_url}/api/jobs/{job_id}/result",
                                     headers={"Authorization": "Bearer " + self.token})
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 60)) as response:
                data = response.read(limit + 1)
                length = response.headers.get("Content-Length")
        except urllib.error.HTTPError as e:
            with e:
                try:
                    answer = json.loads(e.read() or b"{}")
                except ValueError:
                    answer = {}
            raise H3cAppError(f"H3cApp did not send the result of job {job_id} ({e.code} {answer.get('code', '')}): "
                              f"{answer.get('error', '')}".rstrip(": "), answer.get("code") or "download_failed",
                              e.code) from None
        except (urllib.error.URLError, OSError):
            raise _unreachable(self.base_url) from None
        if len(data) > limit:
            raise H3cAppError(f"the result of job {job_id} is over {limit} bytes", "download_failed")
        if length is not None and len(data) != int(length):
            raise H3cAppError(f"the result of job {job_id} arrived cut short", "download_failed")
        return data

    def job(self, job_id):
        status, answer = self.request("GET", "/api/jobs/" + job_id)
        if status != 200:
            raise H3cAppError(f"GET /api/jobs/{job_id} gave {status}: {answer.get('error', answer)}",
                              answer.get("code"), status)
        return answer

    def cancel(self, job_id):
        return self.request("POST", "/api/cancel", {"job_id": job_id})

    def wait(self, job_id, timeout=3600, interval=1.0, interrupted=None, progress=None):
        """The finished job, polling GET /api/jobs/{id}. `interrupted` is
        called each round and raises to stop; the job is cancelled then."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                if interrupted:
                    interrupted()
            except BaseException:
                self.cancel(job_id)
                raise
            job = self.job(job_id)
            if progress:
                progress(job)
            state = job.get("state")
            if state == "completed":
                return job
            if state in ("failed", "cancelled", "interrupted"):
                raise H3cAppError(f"the H3cApp job {job_id} ended {state}: {job.get('message') or ''}".rstrip(": "),
                                  state)
            if time.monotonic() > deadline:
                self.cancel(job_id)
                raise H3cAppError(f"the H3cApp job {job_id} did not finish in {timeout} s; it was cancelled",
                                  "timeout")
            time.sleep(interval)


    def download(self, job_id, folder, interrupted=None, chunk=1 << 20):
        """The job's result file (GET /api/jobs/{id}/result) saved in
        `folder` under its own name (never replacing a file): its path.
        Written to a .part file and renamed once whole."""
        req = urllib.request.Request(f"{self.base_url}/api/jobs/{job_id}/result",
                                     headers={"Authorization": "Bearer " + self.token})
        try:
            response = urllib.request.urlopen(req, timeout=max(self.timeout, 60))
        except urllib.error.HTTPError as e:
            with e:
                try:
                    answer = json.loads(e.read() or b"{}")
                except ValueError:
                    answer = {}
            raise H3cAppError(f"H3cApp did not send the video of job {job_id} ({e.code} {answer.get('code', '')}): "
                              f"{answer.get('error', '')}".rstrip(": "), answer.get("code") or "download_failed",
                              e.code) from None
        except (urllib.error.URLError, OSError):
            raise _unreachable(self.base_url) from None
        with response:
            name = _attachment_name(response.headers.get("Content-Disposition")) or f"{job_id}.mp4"
            length = response.headers.get("Content-Length")
            os.makedirs(folder, exist_ok=True)
            path = _free_path(os.path.join(folder, name))
            part = path + ".part"
            received = 0
            try:
                with open(part, "wb") as f:
                    while True:
                        if interrupted:
                            interrupted()
                        data = response.read(chunk)
                        if not data:
                            break
                        f.write(data)
                        received += len(data)
                if length is not None and received != int(length):
                    raise H3cAppError(f"the video of job {job_id} arrived cut short ({received} of {length} bytes)",
                                      "download_failed")
                os.replace(part, path)
            except BaseException:
                try:
                    os.remove(part)
                except OSError:
                    pass
                raise
        return path


def _attachment_name(disposition):
    """The file name in a Content-Disposition header, as a plain base name."""
    if not disposition or "filename=" not in disposition:
        return None
    name = disposition.split("filename=", 1)[1].strip().strip('"')
    name = os.path.basename(name.replace("\\", "/"))
    return name if name and name not in (".", "..") else None


def _free_path(path):
    stem, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(path) or os.path.exists(path + ".part"):
        path = f"{stem}_{n}{ext}"
        n += 1
    return path


def save_sent(safetensors, digest):
    """For checks only, off unless H3CAPP_SAVE_CONDITIONING names a folder:
    the file sent, as <sha256>.safetensors there (never replacing one)."""
    folder = os.environ.get("H3CAPP_SAVE_CONDITIONING", "").strip()
    if not folder:
        return None
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, digest + ".safetensors")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return path
    with os.fdopen(fd, "wb") as f:
        f.write(safetensors)
    return path


def _copy_choice(copy_video, client, caps):
    """("yes" or "no", whether this H3cApp can send its result file)."""
    copy = copy_video if copy_video in ("yes", "no") else ("no" if is_local(client.base_url) else "yes")
    can_send = bool((caps.get("result") or {}).get("file"))
    if copy == "yes" and not can_send and copy_video == "yes":
        raise H3cAppError("this H3cApp cannot send the video to another machine; update H3cApp, or set "
                          "copy_video to no", "unsupported_version")
    return copy, can_send


def _video_of(client, job, copy, can_send, output_dir, interrupted, log):
    """(MP4 path, job) of a completed job: the path on the Mac running H3cApp,
    or the downloaded copy's with copy "yes"."""
    job_id = job["job_id"]
    path = job.get("result")
    if not path:
        raise H3cAppError(f"the H3cApp job {job_id} completed with no video", "no_output")
    if copy == "yes":
        if not can_send:
            log(f"H3cApp: this H3cApp cannot send the video; {path} is on the machine running H3cApp")
            return path, job
        path = client.download(job_id, output_dir or os.path.join(os.getcwd(), "H3cApp"), interrupted=interrupted)
        job = dict(job, downloaded_to=path)
        log(f"H3cApp: downloaded the video to {path}")
    return path, job


GGUF_INT8_STREAM_CHOICES = ("app setting", "on", "off")


def gguf_int8_stream_choice(value):
    """The node's choice as the params' value: True, False or None (H3cApp's
    own setting)."""
    if value is None or isinstance(value, bool):
        return value
    choices = {"app setting": None, "on": True, "off": False}
    if value not in choices:
        raise H3cAppError(f"gguf_int8_stream must be one of {', '.join(GGUF_INT8_STREAM_CHOICES)}, not {value!r}",
                          "invalid_params")
    return choices[value]


def run(conditioning, seconds=5, size_profile="square-medium", steps=20, seed=None, client_request_id="",
        base_url=DEFAULT_URL, token="", timeout=3600, interrupted=None, progress=None, log=print,
        copy_video="no", output_dir=None, pi_h3_adapter="", output="video", latent=None, denoise=1.0,
        gguf_int8_stream=None):
    """Checks, sends and waits: (MP4 path, job). The path is the file in the
    project open in H3cApp; with copy_video "yes" (or "auto" and H3cApp on
    another machine) the MP4 is downloaded into output_dir and that is the path.

    With output "latent" H3cApp stops after the DiT and nothing is saved in
    its project: ((video bytes, audio bytes, (T, H, W, A)), job), the
    latents checked against the digest H3cApp reports for them.

    With `latent` (ComfyUI's MiniMax H3 audio-video LATENT) H3cApp starts
    from it instead of noise, as ComfyUI's KSampler with `denoise`: the size
    and length are the latent's (seconds and size_profile are not sent), its
    sound is kept, and its video is redrawn from the last steps of
    floor(steps / denoise). `gguf_int8_stream`: True makes H3cApp take the
    int8 weights from its model's own file instead of reading its int8 cache
    file (experimental; no file needed): made from a GGUF (the same video), or
    a ComfyUI int8 safetensors model's values as stored (not with a pi-H3
    adapter). False reads the file, None (or "app setting") follows H3cApp's
    own setting."""
    gguf_int8_stream = gguf_int8_stream_choice(gguf_int8_stream)
    if output not in ("video", "latent"):
        raise H3cAppError(f"output must be video or latent, not {output!r}", "invalid_params")
    denoise = float(denoise)
    if not 0.0 < denoise <= 1.0:
        raise H3cAppError(f"denoise must be greater than 0 and at most 1, not {denoise}", "invalid_params")
    bf16, rows = conditioning_rows(conditioning)
    safetensors = pack_rows(bf16, rows)
    if latent is not None:
        if (pi_h3_adapter or "").strip():
            raise H3cAppError("a pi-H3 adapter brings its own time grid; regenerating from a latent takes none",
                              "unsupported_param")
        latent_video, latent_audio, latent_dims = latent_arrays(latent)
        # All zeros (as Empty MiniMax H3 AV Latent gives): H3cApp makes the
        # sound silent; an older one would keep the zeros, which decode to a hum.
        silent_latent = not latent_audio.strip(b"\x00")
        latent_file = pack_latents(latent_video, latent_audio, latent_dims)
        latent_digest = latents_digest(latent_video, latent_audio, latent_dims)
        params = {"kind": "video", "steps": int(steps), "denoise": denoise}
    else:
        latent_file = latent_digest = None
        silent_latent = False
        params = {"kind": "video", "seconds": int(seconds), "size_profile": size_profile, "steps": int(steps)}
    if seed is not None:
        params["seed"] = str(int(seed)) if int(seed) > 2 ** 53 else int(seed)
    if client_request_id:
        params["client_request_id"] = client_request_id
    adapter = (pi_h3_adapter or "").strip()
    if adapter:
        # A pi-H3 adapter registered in H3cApp, at its own strength and
        # sampling; steps must be its own count (2 or 4).
        params["loras"] = [adapter]
    if output == "latent":
        params["output"] = "latent"
    if gguf_int8_stream is not None:
        params["gguf_int8_stream"] = gguf_int8_stream
    client = H3cAppClient(base_url, token)
    if output == "latent":
        client.check_latent_output()
    if latent_file is not None:
        regenerate = client.check_regenerate(len(latent_file))
        if silent_latent and ((regenerate.get("params") or {}).get("denoise") or {}).get("all_zero_audio") != "silence":
            raise H3cAppError("the latent's sound is all zeros (as Empty MiniMax H3 AV Latent gives); this H3cApp "
                              "keeps it as it is, and zeros decode to a hum. Update H3cApp (it makes such a sound "
                              "silent), or leave \"latent\" unconnected", "unsupported_version")
        if silent_latent:
            log("H3cApp: the latent's sound is all zeros; the video's sound will be silent")
    caps = client.check_external(rows, len(safetensors), {k: v for k, v in params.items() if k != "client_request_id"})
    copy, can_send = _copy_choice(copy_video, client, caps)
    digest = rows_digest(bf16, rows)
    saved = save_sent(safetensors, digest)
    if saved:
        log(f"H3cApp: kept the rows sent in {saved} (H3CAPP_SAVE_CONDITIONING)")
    log(f"H3cApp: sending {rows} rows ({len(safetensors)} bytes, sha256 {digest[:12]}...)")
    if latent_file is not None:
        log(f"H3cApp: regenerating from latents {list(latent_dims)} (sha256 {latent_digest[:12]}...), "
            f"denoise {denoise}")
    accepted = client.generate(params, safetensors, latent=latent_file)
    job_id = accepted["job_id"]
    record = accepted.get("external_conditioning") or {}
    sent = record.get("sha256")
    if sent and sent != digest:
        client.cancel(job_id)
        raise H3cAppError(f"H3cApp read other rows than were sent (sha256 {sent[:12]}... vs {digest[:12]}...)",
                          "digest_mismatch")
    if latent_file is not None:
        taken = (record.get("initial_latents") or {}).get("sha256")
        if taken != latent_digest:
            client.cancel(job_id)
            raise H3cAppError(f"H3cApp read other latents than were sent (sha256 {str(taken)[:12]}... vs "
                              f"{latent_digest[:12]}...)", "digest_mismatch")
    log(f"H3cApp: job {job_id} {accepted.get('state')}")
    job = client.wait(job_id, timeout=timeout, interrupted=interrupted, progress=progress)
    if output == "latent":
        return _latents_of(client, job, log), job
    return _video_of(client, job, copy, can_send, output_dir, interrupted, log)


def _latents_of(client, job, log):
    """(video bytes, audio bytes, dims) of a completed "output": "latent" job,
    checked against the digest it reports."""
    job_id = job["job_id"]
    video, audio, dims = unpack_latents(client.result_bytes(job_id, limit=MAX_LATENT_FILE))
    reported = (job.get("latents") or {}).get("sha256")
    digest = latents_digest(video, audio, dims)
    if not reported:
        raise H3cAppError(f"the H3cApp job {job_id} reports no latents", "no_output")
    if reported != digest:
        raise H3cAppError(f"the latents H3cApp sent are not the ones it reports (sha256 {digest[:12]}... vs "
                          f"{reported[:12]}...)", "digest_mismatch")
    log(f"H3cApp: latents {list(dims)} (sha256 {digest[:12]}...)")
    return video, audio, dims


def decode(latent, client_request_id="", base_url=DEFAULT_URL, token="", timeout=1800, interrupted=None,
           progress=None, log=print, copy_video="no", output_dir=None):
    """ComfyUI's MiniMax H3 audio-video LATENT decoded by H3cApp's own VAEs
    (POST /api/decode) into an MP4 in the project open in H3cApp: (MP4 path,
    job), the path as run() gives it."""
    video, audio, dims = latent_arrays(latent)
    safetensors = pack_latents(video, audio, dims)
    digest = latents_digest(video, audio, dims)
    client = H3cAppClient(base_url, token)
    caps = client.check_decode(len(safetensors))
    copy, can_send = _copy_choice(copy_video, client, caps)
    params = {"client_request_id": client_request_id} if client_request_id else {}
    log(f"H3cApp: sending latents {list(dims)} ({len(safetensors)} bytes, sha256 {digest[:12]}...)")
    accepted = client.decode(params, safetensors)
    job_id = accepted["job_id"]
    sent = (accepted.get("latents") or {}).get("sha256")
    if sent and sent != digest:
        client.cancel(job_id)
        raise H3cAppError(f"H3cApp read other latents than were sent (sha256 {sent[:12]}... vs {digest[:12]}...)",
                          "digest_mismatch")
    log(f"H3cApp: decode job {job_id} {accepted.get('state')}")
    job = client.wait(job_id, timeout=timeout, interrupted=interrupted, progress=progress)
    return _video_of(client, job, copy, can_send, output_dir, interrupted, log)


# Pictures into latents (POST /api/encode/video, P2-5).

PROFILE_SIZES = {}
for _tier, _landscape, _square in (("small", (448, 256), 256), ("medium", (672, 384), 512),
                                   ("large", (960, 544), 768)):
    PROFILE_SIZES[f"square-{_tier}"] = (_square, _square)
    PROFILE_SIZES[f"landscape-{_tier}"] = _landscape
    PROFILE_SIZES[f"portrait-{_tier}"] = (_landscape[1], _landscape[0])
SAMPLE_RATE = 32000


def aligned_frames(seconds):
    """The frame count of `seconds` as H3cApp makes it: 24 a second, up to
    the next 17k + 5."""
    value = max(5, round(seconds * 24))
    return value + (-(value - 5)) % 17


def profile_for(width, height, size_profile="auto"):
    """(width, height) of a size profile; "auto": the medium preset of the
    pictures' shape, as H3cApp chooses for a file."""
    if size_profile in (None, "", "auto"):
        if width > height * 1.15:
            size_profile = "landscape-medium"
        elif height > width * 1.15:
            size_profile = "portrait-medium"
        else:
            size_profile = "square-medium"
    if size_profile not in PROFILE_SIZES:
        raise H3cAppError(f"size_profile {size_profile!r}: one of auto, {', '.join(PROFILE_SIZES)}", "invalid_params")
    return PROFILE_SIZES[size_profile]


def _fill(frames, width, height):
    """Torch frames [F, H, W, 3] in 0..1 scaled to fill width x height and
    centred, the overflow cropped (as H3cApp reads a file)."""
    try:
        import comfy.utils
        return comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
    except ImportError:
        import torch.nn.functional as F
        _, h, w, _ = frames.shape
        scale = max(width / w, height / h)
        new_w, new_h = max(width, round(w * scale)), max(height, round(h * scale))
        x = F.interpolate(frames.movedim(-1, 1), size=(new_h, new_w), mode="bilinear", align_corners=False)
        top, left = (new_h - height) // 2, (new_w - width) // 2
        return x[:, :, top:top + height, left:left + width].movedim(1, -1)


def frames_of_images(images, size_profile="auto", still_seconds=5):
    """(RGB24 bytes [F, H, W, 3], F, width, height) from ComfyUI's IMAGE
    [B, H, W, 3] in 0..1 (taken at 24 fps): the first 17k + 5 frames, up to
    362; one picture is a still of `still_seconds`. Scaled to fill the size
    and centred; without torch (tests) the pictures must already be that size."""
    shape = _shape(images)
    if len(shape) != 4 or shape[3] not in (3, 4) or shape[0] < 1:
        raise H3cAppError(f"the images are {list(shape)}; ComfyUI's IMAGE is [frames, height, width, 3]",
                          "invalid_frames")
    count, height, width = shape[0], shape[1], shape[2]
    target_w, target_h = profile_for(width, height, size_profile)
    if count == 1:
        frames = aligned_frames(still_seconds)
    else:
        if count < 22:
            raise H3cAppError(f"{count} frames: latents need at least 22 (17k + 5), or a single picture for a still",
                              "invalid_frames")
        frames = (min(count, 362) - 5) // 17 * 17 + 5
    if hasattr(images, "detach") and hasattr(images, "dtype"):
        import torch

        t = images.detach().to("cpu", torch.float32)[..., :3]
        t = t[:1].expand(frames, -1, -1, -1) if count == 1 else t[:frames]
        if (height, width) != (target_h, target_w):
            t = _fill(t[:1] if count == 1 else t, target_w, target_h)
            if count == 1:
                t = t.expand(frames, -1, -1, -1)
        u8 = (t.clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
        return u8.numpy().tobytes(), frames, target_w, target_h
    if (height, width) != (target_h, target_w):
        raise H3cAppError(f"the images are {width}x{height}; resizing to {target_w}x{target_h} needs torch",
                          "invalid_frames")
    rows = _tensor_list(images)
    picked = [rows[0]] * frames if count == 1 else rows[:frames]
    out = bytearray()
    for frame in picked:
        for row in frame:
            for pixel in row:
                for value in pixel[:3]:
                    out.append(max(0, min(255, round(float(value) * 255))))
    return bytes(out), frames, target_w, target_h


def pcm_of_audio(audio, frames):
    """(F32 bytes [2, samples] channel-major, samples) of ComfyUI's AUDIO
    ({"waveform": [B, C, L], "sample_rate"}) at 32 kHz, cut to the frames'
    length (H3cApp pads a shorter sound with silence); None: no sound."""
    if audio is None:
        return None, 0
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise H3cAppError("this is not ComfyUI's AUDIO (a dict with \"waveform\" and \"sample_rate\")",
                          "invalid_frames")
    rate = int(audio["sample_rate"])
    wave = audio["waveform"]
    shape = _shape(wave)
    if len(shape) != 3 or shape[0] < 1 or shape[1] < 1 or shape[2] < 1:
        raise H3cAppError(f"the waveform is {list(shape)}; ComfyUI's AUDIO is [batch, channels, samples]",
                          "invalid_frames")
    samples = round(frames * 40 / 24) * 800
    if hasattr(wave, "detach") and hasattr(wave, "dtype"):
        import torch

        w = wave.detach().to("cpu", torch.float32)[0]
        if rate != SAMPLE_RATE:
            try:
                import torchaudio
            except ImportError:
                raise H3cAppError(f"the sound is at {rate} Hz; resampling it to 32 kHz needs torchaudio",
                                  "invalid_frames") from None
            w = torchaudio.functional.resample(w, rate, SAMPLE_RATE)
        w = w.repeat(2, 1) if w.shape[0] == 1 else w[:2]
        w = w[:, :samples].contiguous()
        if not torch.isfinite(w).all():
            raise H3cAppError("the sound has a value that is not finite", "invalid_frames")
        return w.numpy().astype("<f4").tobytes(), int(w.shape[1])
    if rate != SAMPLE_RATE:
        raise H3cAppError(f"the sound is at {rate} Hz; resampling it to 32 kHz needs torch", "invalid_frames")
    channels = _tensor_list(wave)[0]
    channels = [channels[0], channels[0]] if len(channels) == 1 else channels[:2]
    channels = [[float(v) for v in channel[:samples]] for channel in channels]
    flat = channels[0] + channels[1]
    if any(v != v or v in (float("inf"), float("-inf")) for v in flat):
        raise H3cAppError("the sound has a value that is not finite", "invalid_frames")
    return struct.pack(f"<{len(flat)}f", *flat), len(channels[0])


def pack_frames(rgb, frames, width, height, pcm=None, samples=0):
    """The "frames" part POST /api/encode/video takes: "frames" U8
    [F, H, W, 3] and optionally "audio" F32 [2, samples] at 32 kHz."""
    if len(rgb) != frames * height * width * 3:
        raise H3cAppError("the frames' bytes do not match their shape", "invalid_frames")
    header = {"__metadata__": {"fps": "24"},
              "frames": {"dtype": "U8", "shape": [frames, height, width, 3], "data_offsets": [0, len(rgb)]}}
    if pcm is not None:
        if len(pcm) != 2 * samples * 4:
            raise H3cAppError("the sound's bytes do not match its length", "invalid_frames")
        header["__metadata__"]["sample_rate"] = str(SAMPLE_RATE)
        header["audio"] = {"dtype": "F32", "shape": [2, samples], "data_offsets": [len(rgb), len(rgb) + len(pcm)]}
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + rgb + (pcm or b"")


def encode_video(images, audio=None, size_profile="auto", still_seconds=5, base_url=DEFAULT_URL, token="",
                 timeout=1800, client_request_id="", interrupted=None, progress=None, log=print):
    """ComfyUI's IMAGE (and AUDIO) encoded by H3cApp's own VAEs (POST
    /api/encode/video) into MiniMax H3 latents: ((video bytes, audio bytes,
    dims), job). What H3cApp received and the latents it gives are checked
    against the digests it reports."""
    rgb, frames, width, height = frames_of_images(images, size_profile, still_seconds)
    pcm, samples = pcm_of_audio(audio, frames)
    blob = pack_frames(rgb, frames, width, height, pcm, samples)
    digest = hashlib.sha256(blob).hexdigest()
    client = H3cAppClient(base_url, token)
    client.check_encode_video(len(blob))
    params = {"client_request_id": client_request_id} if client_request_id else {}
    sound = f", sound {samples / SAMPLE_RATE:.2f} s" if pcm is not None else ", silence"
    log(f"H3cApp: sending {frames} frames at {width}x{height}{sound} ({len(blob)} bytes, sha256 {digest[:12]}...)")
    accepted = client.encode_video(params, blob)
    job_id = accepted["job_id"]
    taken = (accepted.get("source") or {}).get("sha256")
    if taken and taken != digest:
        client.cancel(job_id)
        raise H3cAppError(f"H3cApp read other frames than were sent (sha256 {taken[:12]}... vs {digest[:12]}...)",
                          "digest_mismatch")
    log(f"H3cApp: encode job {job_id} {accepted.get('state')}")
    job = client.wait(job_id, timeout=timeout, interrupted=interrupted, progress=progress)
    return _latents_of(client, job, log), job


def encode(prompt, base_url=DEFAULT_URL, token="", timeout=900, client_request_id="", interrupted=None,
           progress=None, log=print):
    """H3cApp's own text encoder on `prompt` (POST /api/encode/text):
    (BF16 bytes [rows, 5120], row count, job). The rows are checked against
    the digest H3cApp reports for them."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise H3cAppError("the prompt is empty", "invalid_params")
    client = H3cAppClient(base_url, token)
    accepted = client.encode_text(prompt, client_request_id)
    job_id = accepted["job_id"]
    log(f"H3cApp: encoding the prompt, job {job_id} {accepted.get('state')}")
    job = client.wait(job_id, timeout=timeout, interrupted=interrupted, progress=progress)
    bf16, rows, source = unpack_rows(client.result_bytes(job_id))
    reported = (job.get("conditioning") or {}).get("sha256")
    digest = rows_digest(bf16, rows, source)
    if reported and reported != digest:
        raise H3cAppError(f"the rows H3cApp sent are not the ones it reports (sha256 {digest[:12]}... vs "
                          f"{reported[:12]}...)", "digest_mismatch")
    log(f"H3cApp: {rows} rows (sha256 {digest[:12]}...)")
    return bf16, rows, job
