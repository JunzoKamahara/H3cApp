"""make_appcast.py with a stand-in for Sparkle's sign_update (no keys needed)."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import textwrap
import unittest

import check_appcast as policy
import make_appcast

FAKE_SIGN_UPDATE = textwrap.dedent("""\
    #!/usr/bin/env python3
    import sys
    args = sys.argv[1:]
    path = args[-1]
    if "--verify" in args:
        sys.exit(0 if open(path).read().endswith("<!-- fake-signature -->\\n") else 1)
    if "-p" in args:
        print("FAKE+SIG/" + str(len(open(path, "rb").read())) + "==")
    else:
        with open(path, "a") as f:
            f.write("<!-- fake-signature -->\\n")
    """)


class MakeAppcastTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.sign = self.dir / "sign_update"
        self.sign.write_text(FAKE_SIGN_UPDATE)
        self.sign.chmod(0o755)
        self.verify = self.dir / "verify"
        self.verify.mkdir()
        (self.dir / "ja.html").write_text("<ul><li>日本語の説明</li></ul>", encoding="utf-8")
        (self.dir / "en.html").write_text("<ul><li>English notes</li></ul>", encoding="utf-8")

    def dmg(self, build, version, result="PASS", environment=True, content=None):
        path = self.dir / f"H3cApp-{version}.dmg"
        path.write_bytes(content or f"dmg {version} {build}".encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.verify / f"verify-{digest}.json").write_text(json.dumps({
            "result": result, "failures": 0 if result == "PASS" else 1, "sha256": digest,
            "length": path.stat().st_size, "version": version, "build": str(build),
            "minimumSystemVersion": "15.0", "environmentCompared": environment}))
        return path

    def make(self, dmg, *extra, output="out.xml", previous=None):
        args = ["--dmg", str(dmg), "--verify-dir", str(self.verify),
                "--notes-ja", str(self.dir / "ja.html"), "--notes-en", str(self.dir / "en.html"),
                "--output", str(self.dir / output), "--sign-update", str(self.sign),
                "--pub-date", "Sun, 13 Dec 2026 10:00:00 +0900"]
        args += ["--previous", str(self.dir / previous)] if previous else ["--initial"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            status = make_appcast.main(args + list(extra))
        return status, err.getvalue()

    def test_first_release_is_signed_and_passes_the_policy(self):
        status, err = self.make(self.dmg(51, "0.14.0"), "--severity", "normal")
        self.assertEqual(status, 0, err)
        text = (self.dir / "out.xml").read_text(encoding="utf-8")
        self.assertTrue(text.endswith("<!-- fake-signature -->\n"))
        self.assertIn("https://github.com/JunzoKamahara/H3cApp/releases/download/v0.14.0/H3cApp-0.14.0.dmg", text)
        self.assertIn('xml:lang="ja"><![CDATA[<ul><li>日本語の説明</li></ul>]]>', text)
        release = policy.read_feed(self.dir / "out.xml")[51]
        self.assertEqual(release.enclosure[1], str(len(b"dmg 0.14.0 51")))
        self.assertEqual(release.enclosure[2], f"FAKE+SIG/{len(b'dmg 0.14.0 51')}==")
        self.assertIsNone(release.fixed)

    def test_a_later_normal_release_inherits_the_security_boundary(self):
        status, err = self.make(self.dmg(51, "0.14.0"), "--severity", "security",
                                "--security-summary-ja", "影響", "--security-summary-en", "Impact",
                                output="51.xml")
        self.assertEqual(status, 0, err)
        status, err = self.make(self.dmg(52, "0.14.1"), "--severity", "normal", output="52.xml", previous="51.xml")
        self.assertEqual(status, 0, err)
        feed = policy.read_feed(self.dir / "52.xml")
        self.assertEqual(sorted(feed), [51, 52])
        self.assertEqual(feed[52].fixed, 51)
        self.assertEqual(dict(feed[52].summaries), {"ja": "影響", "en": "Impact"})
        self.assertEqual(feed[52].level_for(50), "security")
        self.assertEqual(feed[52].level_for(51), "normal")
        self.assertEqual(feed[51], policy.read_feed(self.dir / "51.xml")[51])

    def test_a_security_release_needs_both_summaries(self):
        status, err = self.make(self.dmg(51, "0.14.0"), "--severity", "security", "--security-summary-ja", "影響")
        self.assertEqual(status, 1)
        self.assertIn("security-summary-en", err)
        self.assertFalse((self.dir / "out.xml").exists())

    def test_a_dmg_that_failed_or_was_not_checked_is_refused(self):
        status, err = self.make(self.dmg(51, "0.14.0", result="FAIL"), "--severity", "normal")
        self.assertEqual(status, 1)
        self.assertIn("did not pass", err)
        status, err = self.make(self.dmg(51, "0.14.0", environment=False), "--severity", "normal")
        self.assertEqual(status, 1)
        changed = self.dmg(51, "0.14.0")
        changed.write_bytes(b"changed after the check")
        status, err = self.make(changed, "--severity", "normal")
        self.assertEqual(status, 1)
        self.assertIn("no verify_dmg.sh summary", err)

    def test_the_same_build_cannot_be_published_twice(self):
        self.assertEqual(self.make(self.dmg(51, "0.14.0"), "--severity", "normal", output="51.xml")[0], 0)
        status, err = self.make(self.dmg(51, "0.14.0", content=b"rebuilt"), "--severity", "normal",
                                output="again.xml", previous="51.xml")
        self.assertEqual(status, 1)
        self.assertIn("duplicate build 51", err)

    def test_test_feeds_keep_away_from_the_release_key_and_host(self):
        dmg = self.dmg(9001, "0.99.0", result="FAIL", environment=False)
        status, err = self.make(dmg, "--severity", "normal", "--test")
        self.assertEqual(status, 1)
        self.assertIn("--test refuses", err)
        status, err = self.make(dmg, "--severity", "normal", "--test", "--account", "dev.kamahara.h3c-app.updtest",
                                "--url", "http://127.0.0.1:8431/H3cApp-0.99.0.dmg")
        self.assertEqual(status, 0, err)
        status, err = self.make(self.dmg(51, "0.14.0"), "--severity", "normal",
                                "--url", "http://127.0.0.1:8431/H3cApp-0.14.0.dmg")
        self.assertEqual(status, 1)
        self.assertIn("versioned GitHub release URL", err)

    def test_notes_cannot_break_out_of_cdata(self):
        (self.dir / "en.html").write_text("<p>]]><x/></p>", encoding="utf-8")
        status, err = self.make(self.dmg(51, "0.14.0"), "--severity", "normal")
        self.assertEqual(status, 1)
        self.assertIn("]]>", err)


if __name__ == "__main__":
    unittest.main()
