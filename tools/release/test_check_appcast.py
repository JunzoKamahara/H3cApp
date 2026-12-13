"""Release-side tests; the macOS signed-update and UI cases are specified separately."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import check_appcast as policy


def item(build, severity="normal", fixed=None, summaries=None, version="1.0"):
    if summaries is None:
        summaries = {"ja": "修正の影響", "en": "Impact of the fix"} if fixed is not None else {}
    boundary = "" if fixed is None else f"<h3c:securityFixedInBuild>{fixed}</h3c:securityFixedInBuild>"
    notes = "".join(f'<h3c:securitySummary xml:lang="{k}">{v}</h3c:securitySummary>'
                    for k, v in summaries.items())
    return (f"<item><sparkle:version>{build}</sparkle:version>"
            f"<sparkle:shortVersionString>{version}</sparkle:shortVersionString>"
            f"<h3c:severity>{severity}</h3c:severity>{boundary}{notes}"
            f'<enclosure url="https://example.test/{build}.dmg" length="1" '
            f'sparkle:edSignature="fixture-only"/></item>')


def rss(*items):
    return (f'<rss xmlns:sparkle="{policy.SPARKLE}" xmlns:h3c="{policy.H3C}">'
            f'<channel>{"".join(items)}</channel></rss>')


class AppcastTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "candidate.xml"

    def read(self, *items):
        self.path.write_text(rss(*items), encoding="utf-8")
        return policy.read_feed(self.path)

    def test_u3_cumulative_skip_and_next_build(self):
        previous = self.read(item(49, "security", 49), item(48))
        published = self.read(item(50, fixed=49))
        policy.validate(published, previous)
        self.assertEqual(published[50].level_for(48), "security")
        self.assertEqual(published[50].level_for(49), "normal")
        with self.assertRaises(policy.PolicyError):
            published[50].level_for(50)

    def test_important_remains_important_after_fix(self):
        release = self.read(item(51, "important", 49))[51]
        self.assertEqual(release.level_for(48), "security")
        self.assertEqual(release.level_for(49), "important")

    def test_repeated_fixes_and_item_order(self):
        releases = self.read(item(53, fixed=52), item(50, fixed=49),
                             item(52, "security", 52), item(49, "security", 49))
        policy.validate(releases)
        self.assertEqual(releases[53].level_for(51), "security")

    def test_boundary_cannot_disappear_regress_or_jump(self):
        previous = self.read(item(49, "security", 49))
        for fixed in (None, 48, 50):
            with self.subTest(fixed=fixed), self.assertRaises(policy.PolicyError):
                policy.validate(self.read(item(51, fixed=fixed)), previous)

    def test_dropped_history_is_preserved_between_publications(self):
        full = self.read(item(48), item(49, "security", 49), item(50, fixed=49))
        pruned = self.read(item(48), item(50, fixed=49))
        policy.validate(pruned, full)
        policy.validate(self.read(item(51, fixed=49)), pruned)
        with self.assertRaises(policy.PolicyError):
            policy.validate(self.read(item(51)), pruned)

    def test_malformed_metadata_is_rejected(self):
        good = item(49, "security", 49)
        for xml in (item(49, "unknown"), item(49, "security"), item(49, fixed=50),
                    item(49, fixed=49), item(49, "security", 48),
                    good.replace("<h3c:severity>security</h3c:severity>", ""),
                    good.replace("security</h3c:severity>", "</h3c:severity>"),
                    good.replace("</h3c:severity>", "</h3c:severity><h3c:severity>normal</h3c:severity>"),
                    good.replace("</h3c:securityFixedInBuild>", "</h3c:securityFixedInBuild><h3c:securityFixedInBuild>49</h3c:securityFixedInBuild>"),
                    good.replace("xml:lang=\"en\"", "xml:lang=\"ja\""),
                    item(49, "security", 49, {"en": "only one language"}),
                    item(49, "security", 49, {"en": " ", "ja": "修正"}),
                    item(49, summaries={"ja": "修正", "en": "Fix"}),
                    good.replace("<enclosure ", "<enclosure xmlns:sparkle=\"urn:wrong\" ")):
            with self.subTest(xml=xml), self.assertRaises(policy.PolicyError):
                self.read(xml)

    def test_build_numbers(self):
        for raw in ("-1", "+1", "2.0", "01", "１２", str(2**64), ""):
            with self.subTest(raw=raw), self.assertRaises(policy.PolicyError):
                self.read(item(50, fixed=raw))
        self.assertIn(2**64-1, self.read(item(2**64-1)))

    def test_bad_prefix_or_skipping_policy(self):
        xml = item(49)
        for tag in ("criticalUpdate", "minimumAutoupdateVersion", "ignoreSkippedUpgradesBelowVersion"):
            for extra in (f"<sparkle:{tag}/>", f"<sparkle:tags><sparkle:{tag}/></sparkle:tags>"):
                with self.subTest(tag=tag), self.assertRaises(policy.PolicyError):
                    self.read(xml.replace("</item>", extra + "</item>"))
        for extra in (f'<other:severity xmlns:other="{policy.H3C}">normal</other:severity>',
                      '<notes><h3c:securityFixedInBuild>48</h3c:securityFixedInBuild></notes>',
                      '<h3c:severity xmlns:h3c="urn:other">normal</h3c:severity>',
                      '<sparkle:criticalUpdate xmlns:sparkle="urn:other"/>'):
            with self.subTest(extra=extra), self.assertRaises(policy.PolicyError):
                self.read(xml.replace("</item>", extra + "</item>"))

    def test_history_rewrites_and_duplicates(self):
        previous = self.read(item(48), item(50))
        for xml in (item(47), item(49), item(50, "important"), item(50, version="2.0"),
                    item(50).replace("50.dmg", "new.dmg")):
            with self.subTest(xml=xml), self.assertRaises(policy.PolicyError):
                policy.validate(self.read(xml), previous)
        with self.assertRaises(policy.PolicyError):
            self.read(item(50), item(50))

    def test_cli_status_and_mode(self):
        script = Path(__file__).with_name("check_appcast.py")
        self.read(item(50, fixed=49))
        cmd = [sys.executable, str(script), str(self.path)]
        result = subprocess.run(cmd + ["--initial", "--installed-build", "48"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("48 -> 50: security", result.stdout)
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.path.write_text("<rss>", encoding="utf-8")
        self.assertNotEqual(subprocess.run(cmd + ["--initial"], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
