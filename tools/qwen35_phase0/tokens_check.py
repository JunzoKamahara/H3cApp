#!/usr/bin/env python3
"""The engine's tokenizer (build/bin/h3_tokenize) against transformers' on
text files: which files cut differently, and where.

    tokens_check.py <tokenizer folder> <h3_tokenize> <file> [<file> ...]
"""
import subprocess
import sys

from transformers import AutoTokenizer


def main():
    folder, tool, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    tokenizer = AutoTokenizer.from_pretrained(folder)
    engine = {}
    for at in range(0, len(files), 200):
        out = subprocess.run([tool, folder + "/tokenizer.json"] + files[at:at + 200],
                             capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            name, *ids = line.split(" ")
            engine[name] = [int(v) for v in ids]
    bad = 0
    for name in files:
        text = open(name, encoding="utf-8").read()
        expected = tokenizer.encode(text, add_special_tokens=False)
        if engine[name] != expected:
            bad += 1
            got = engine[name]
            at = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b), min(len(got), len(expected)))
            print("DIFFER %s at token %d: engine %s, transformers %s (%r)" % (
                name, at, got[at:at + 4], expected[at:at + 4], tokenizer.decode(expected[at:at + 4])))
    print("%d of %d files cut the same" % (len(files) - bad, len(files)))


if __name__ == "__main__":
    main()
