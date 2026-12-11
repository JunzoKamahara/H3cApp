#!/usr/bin/env python3
"""L0 of docs/plans/PROMPT_PLAN.ja.md: is a model folder the one the app's
catalog pins (TextEncoderCatalog.swift at a given tag), and does it hold
what text generation needs? Reads only; writes nothing into the folder.

    python3 tools/prompt_l0/check_shared.py <model folder> [--tag v0.13.1] [--hash]

Prints, for the catalog component whose repository matches the folder's
H3_TEXT_ENCODER_PROVENANCE.json: each pinned file's size (and SHA-256 with
--hash) against the folder and the record; the text model's shape; whether
the vocabulary projection can reuse the input embedding (tied, no lm_head);
the final norm; the chat template. Standard library only.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

CATALOG = "native/H3Spike/Sources/H3cApp/TextEncoderCatalog.swift"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def catalog(tag):
    source = subprocess.run(["git", "-C", REPO_ROOT, "show", "%s:%s" % (tag, CATALOG)],
                            capture_output=True, text=True, check=True).stdout
    components = []
    for block in re.split(r"\n\s*TextEncoderComponent\(", source)[1:]:
        head = re.search(r'id: "([^"]+)", repo: "([^"]+)", revision: "([0-9a-f]+)"', block)
        files = re.findall(r'TextEncoderFile\(path: "([^"]+)", bytes: (\d+),\s*sha256: "([0-9a-f]+)"\)', block)
        if head:
            components.append({"id": head.group(1), "repo": head.group(2), "revision": head.group(3),
                               "files": [(p, int(b), h) for p, b, h in files]})
    return components


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_names(folder):
    names = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".safetensors"):
            with open(os.path.join(folder, name), "rb") as handle:
                size = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(size))
            for key, value in header.items():
                if key != "__metadata__":
                    names[key] = value
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder")
    parser.add_argument("--tag", default="v0.13.1")
    parser.add_argument("--hash", action="store_true", help="hash every pinned file")
    arguments = parser.parse_args()
    folder = arguments.folder.rstrip("/")
    record = json.load(open(os.path.join(folder, "H3_TEXT_ENCODER_PROVENANCE.json")))
    matches = [c for c in catalog(arguments.tag) if c["repo"] == record.get("repo")]
    if not matches:
        sys.exit("no catalog component for %s at %s" % (record.get("repo"), arguments.tag))
    component = matches[0]
    problems = []
    print("%s  %s @ %s (catalog %s, record %s)" % (component["id"], component["repo"],
          component["revision"][:8], arguments.tag, (record.get("revision") or "")[:8]))
    if record.get("revision") != component["revision"]:
        problems.append("record revision differs")
    for path, size, digest in component["files"]:
        full = os.path.join(folder, path)
        actual = os.path.getsize(full) if os.path.exists(full) else None
        recorded = (record.get("files") or {}).get(path, {})
        line = "  %-40s %12s bytes" % (path, actual)
        if actual != size:
            problems.append("%s size %s, pinned %d" % (path, actual, size))
        if recorded.get("sha256") != digest:
            problems.append("%s: record hash differs from the catalog" % path)
        if arguments.hash and actual == size:
            ok = sha256(full) == digest
            line += "  sha256 %s" % ("ok" if ok else "DIFFERS")
            if not ok:
                problems.append("%s sha256 differs" % path)
        print(line)
    config = json.load(open(os.path.join(folder, "config.json")))
    text = config.get("text_config", config)
    names = tensor_names(folder)
    tied = config.get("tie_word_embeddings", text.get("tie_word_embeddings"))
    head = [n for n in names if n.endswith("lm_head.weight")]
    norm = "model.language_model.norm.weight" in names
    embed = names.get("model.language_model.embed_tokens.weight", {})
    layers = {int(m.group(1)) for n in names
              for m in [re.match(r"model\.language_model\.layers\.(\d+)\.", n)] if m}
    template = "chat_template" in json.load(open(os.path.join(folder, "tokenizer_config.json")))
    print("  text model: %d layers in config, %d in the weights; hidden %d; heads %d/%d kv; head dim %d; vocab %d" % (
        text["num_hidden_layers"], len(layers), text["hidden_size"], text["num_attention_heads"],
        text["num_key_value_heads"], text.get("head_dim", 0), text["vocab_size"]))
    print("  tied embeddings %s; lm_head tensors %d; final norm %s; embedding %s %s; chat template in tokenizer_config %s" % (
        tied, len(head), norm, embed.get("dtype"), embed.get("shape"), template))
    if len(layers) != text["num_hidden_layers"]:
        problems.append("the weights do not hold every layer")
    if not norm:
        problems.append("no final norm")
    if not head and not tied:
        problems.append("no output projection")
    if not template:
        problems.append("no chat template")
    print("  -> %s" % ("ready for text generation" if not problems else "; ".join(problems)))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
