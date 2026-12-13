#!/usr/bin/env python3
"""Add a checked, final DMG to H3cApp's appcast and sign the feed.

Steps 2 and 3 of the publishing order (CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md
6.5): the enclosure's EdDSA signature and length come from the final DMG's
bytes, the new item carries the severity and the security boundary (inherited
from the last published item unless this release is a new fix), the whole
feed passes check_appcast.py against the last published feed, and only then
Sparkle's sign_update signs it. The DMG must have passed verify_dmg.sh: its
summary (verify-<sha256>.json) is read for the version, build and result.

    python3 tools/release/make_appcast.py --dmg H3cApp-0.14.0.dmg \\
        --verify-dir verify-logs --severity normal \\
        --notes-ja notes-ja.html --notes-en notes-en.html \\
        --previous docs/appcast.xml --output appcast.xml

The output is the final bytes to publish: do not edit it afterwards (that
breaks its signature). --test is for test feeds only: it accepts a DMG that
failed verify_dmg.sh (not notarized) but refuses the release key's account
and the release download host.
"""

import argparse
from datetime import datetime
from email.utils import format_datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from xml.dom import minidom
from xml.sax.saxutils import escape, quoteattr

import check_appcast as policy

RELEASE_ACCOUNT = "dev.kamahara.h3c-app"
RELEASE_DOWNLOAD = "https://github.com/JunzoKamahara/H3cApp/releases/download/"
SITE = "https://junzokamahara.github.io/H3cApp/"
# Where package_app.sh's build leaves Sparkle's tools (its scratch folder).
DEFAULT_SIGN_UPDATE = Path(os.environ.get("TMPDIR", "/tmp/") + "H3cApp-build-scratch/artifacts/sparkle/Sparkle/bin/sign_update")


class AppcastError(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_verification(dmg, verify_dir, test):
    digest = sha256(dmg)
    path = Path(verify_dir) / f"verify-{digest}.json"
    if not path.exists():
        raise AppcastError(f"no verify_dmg.sh summary for this DMG ({path}); run verify_dmg.sh on the final DMG")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("sha256") != digest or summary.get("length") != dmg.stat().st_size:
        raise AppcastError(f"{path} does not describe this DMG")
    if not test and (summary.get("result") != "PASS" or not summary.get("environmentCompared")):
        raise AppcastError(f"the DMG did not pass verify_dmg.sh with the release environment compared: {summary.get('result')}")
    policy.build_number(str(summary.get("build", "")))
    return summary


def cdata(text, name):
    if "]]>" in text:
        raise AppcastError(f"{name} contains ']]>'")
    if not text.strip():
        raise AppcastError(f"{name} is empty")
    return f"<![CDATA[{text.strip()}]]>"


def previous_items(path):
    """The last published feed's items, as XML text, and its policy view."""
    releases = policy.read_feed(path)
    with minidom.parse(str(path)) as doc:
        channel = policy.elements(doc.documentElement, None, "channel")[0]
        items = [node.toxml() for node in policy.elements(channel, None, "item")]
    return items, releases


def make_item(args, summary, signature, url, inherited):
    build = int(summary["build"])
    if args.severity == "security":
        fixed = build
        summaries = {}
    elif inherited is not None:
        fixed = inherited.fixed
        summaries = dict(inherited.summaries)
    else:
        fixed, summaries = None, {}
    if args.security_summary_ja is not None:
        summaries["ja"] = args.security_summary_ja
    if args.security_summary_en is not None:
        summaries["en"] = args.security_summary_en
    if fixed is None and summaries:
        raise AppcastError("a security summary needs a security release or an inherited boundary")
    if fixed is not None and not (summaries.get("ja", "").strip() and summaries.get("en", "").strip()):
        raise AppcastError("a security boundary needs --security-summary-ja and --security-summary-en")

    lines = [
        "<item>",
        f"<title>{escape('H3cApp ' + summary['version'])}</title>",
        f"<pubDate>{escape(args.pub_date or format_datetime(datetime.now().astimezone()))}</pubDate>",
        f"<sparkle:version>{build}</sparkle:version>",
        f"<sparkle:shortVersionString>{escape(summary['version'])}</sparkle:shortVersionString>",
        f"<sparkle:minimumSystemVersion>{escape(summary['minimumSystemVersion'])}</sparkle:minimumSystemVersion>",
        f"<h3c:severity>{args.severity}</h3c:severity>",
    ]
    if fixed is not None:
        lines.append(f"<h3c:securityFixedInBuild>{fixed}</h3c:securityFixedInBuild>")
        for lang in ("ja", "en"):
            lines.append(f'<h3c:securitySummary xml:lang="{lang}">{escape(summaries[lang].strip())}</h3c:securitySummary>')
    for lang, notes in (("ja", args.notes_ja), ("en", args.notes_en)):
        lines.append(f'<description xml:lang="{lang}">{cdata(notes.read_text(encoding="utf-8"), notes.name)}</description>')
    lines.append(f"<enclosure url={quoteattr(url)} length=\"{summary['length']}\" "
                 f"type=\"application/x-apple-diskimage\" sparkle:edSignature={quoteattr(signature)}/>")
    lines.append("</item>")
    return "\n".join(lines)


def feed_text(items):
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<rss version="2.0" xmlns:sparkle="{policy.SPARKLE}" xmlns:h3c="{policy.H3C}">\n'
        "<channel>\n"
        "<title>H3cApp</title>\n"
        f"<link>{SITE}</link>\n"
        "<description>H3cApp updates</description>\n"
        + "\n".join(items) + "\n"
        "</channel>\n"
        "</rss>\n"
    )


def run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise AppcastError(f"{' '.join(map(str, command))} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dmg", type=Path, required=True)
    parser.add_argument("--verify-dir", type=Path, required=True)
    parser.add_argument("--severity", choices=sorted(policy.LEVELS), required=True)
    parser.add_argument("--security-summary-ja")
    parser.add_argument("--security-summary-en")
    parser.add_argument("--notes-ja", type=Path, required=True, help="HTML fragment")
    parser.add_argument("--notes-en", type=Path, required=True, help="HTML fragment")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--initial", action="store_true", help="the first feed: nothing published before")
    mode.add_argument("--previous", type=Path, help="the last published feed (docs/appcast.xml as served)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", help="download URL (default: the GitHub release of this version)")
    parser.add_argument("--account", default=RELEASE_ACCOUNT, help="keychain account of the EdDSA key")
    parser.add_argument("--sign-update", type=Path, default=DEFAULT_SIGN_UPDATE)
    parser.add_argument("--pub-date", help="RFC 2822 date (default: now)")
    parser.add_argument("--test", action="store_true", help="a test feed (see above)")
    args = parser.parse_args(argv)

    try:
        summary = read_verification(args.dmg, args.verify_dir, args.test)
        version = summary["version"]
        url = args.url or f"{RELEASE_DOWNLOAD}v{version}/H3cApp-{version}.dmg"
        if args.test:
            if args.account == RELEASE_ACCOUNT or url.startswith(RELEASE_DOWNLOAD):
                raise AppcastError("--test refuses the release key and the release download host")
        else:
            if args.account != RELEASE_ACCOUNT or not url.startswith(RELEASE_DOWNLOAD + f"v{version}/"):
                raise AppcastError("a release uses the release key and the versioned GitHub release URL")
        if version not in url:
            raise AppcastError(f"the download URL does not name version {version}")

        items, previous = ([], None) if args.initial else previous_items(args.previous)
        inherited = previous[max(previous)] if previous else None
        signature = run([args.sign_update, "--account", args.account, "-p", args.dmg]).strip()
        if not signature or any(ch.isspace() for ch in signature):
            raise AppcastError(f"unexpected signature from sign_update: {signature!r}")
        text = feed_text([make_item(args, summary, signature, url, inherited)] + items)

        with tempfile.TemporaryDirectory() as tmp:
            draft = Path(tmp) / "appcast.xml"
            draft.write_text(text, encoding="utf-8")
            candidate = policy.read_feed(draft)
            policy.validate(candidate, previous)
            run([args.sign_update, "--account", args.account, draft])
            run([args.sign_update, "--account", args.account, "--verify", draft])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(draft, args.output)
    except (AppcastError, policy.PolicyError, OSError, KeyError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    newest = candidate[max(candidate)]
    print(f"signed {args.output}: build {newest.build} ({newest.version}), {newest.severity}, "
          f"boundary {newest.fixed}, {len(candidate)} items, sha256 {sha256(args.output)}")
    for build in sorted(candidate)[:-1][-3:]:
        print(f"  from build {build}: {newest.level_for(build)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
