"""Exercise the release check's decisions using fixture command output."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("macos_release_environment.sh")


class ReleaseEnvironmentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.env = {**os.environ, "PATH": str(self.root)}
        for name in ("awk", "diff"):
            (self.root / name).symlink_to(shutil.which(name))
        self.command("uname", 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac')
        self.command("sw_vers", 'case "$1" in -productVersion) echo 15.5;; -buildVersion) echo TEST_OS;; esac')
        self.command("xcrun", 'case "$1" in --find) echo /Xcode/usr/bin/clang;; --sdk) echo 15.5;; esac')
        self.command("xcodebuild", "echo 'Xcode 16.4'; echo 'Build version TEST_XCODE'")
        self.command("syspolicy_check", "exit 0")

    def command(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        path.chmod(0o755)

    def invoke(self, *args):
        return subprocess.run(["/bin/sh", str(SCRIPT), *args], env=self.env,
                              capture_output=True, text=True)

    def test_xcode_profile_and_os_build_drift(self):
        original = self.invoke("--record")
        self.assertEqual(original.returncode, 0, original.stderr)
        self.assertIn("Build version TEST_XCODE", original.stdout)
        profile = self.root / "pinned.txt"
        profile.write_text(original.stdout, encoding="utf-8")
        match = self.invoke("--expect", str(profile))
        self.assertEqual(match.returncode, 0, match.stderr)
        self.assertEqual(match.stdout, original.stdout)
        self.command("sw_vers", 'case "$1" in -productVersion) echo 15.5;; -buildVersion) echo NEW_OS;; esac')
        changed = self.invoke("--expect", str(profile))
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("+build=NEW_OS", changed.stdout)

    def test_standalone_tools_use_active_receipt(self):
        self.command("xcrun", 'case "$1" in --find) echo /Library/Developer/CommandLineTools/usr/bin/clang;; --sdk) echo 15.5;; esac')
        self.command("pkgutil", "echo 'version: TEST_CLT'")
        (self.root / "xcodebuild").unlink()
        result = self.invoke("--record")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Command Line Tools TEST_CLT", result.stdout)

    def test_unsupported_os_and_missing_checker(self):
        (self.root / "syspolicy_check").unlink()
        missing = self.invoke("--record")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("syspolicy_check", missing.stderr)
        self.command("sw_vers", "echo 14.7")
        old = self.invoke("--record")
        self.assertNotEqual(old.returncode, 0)
        self.assertIn("14.7", old.stderr)
        self.command("uname", "echo Linux")
        self.assertNotEqual(self.invoke("--record").returncode, 0)

    def test_invalid_arguments(self):
        self.assertEqual(self.invoke().returncode, 2)
        self.assertEqual(self.invoke("--expect", str(self.root / "absent")).returncode, 2)
