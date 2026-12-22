"""X03 (issue #18 v1.1 rev. 3): the bundle check refuses a decoder with more
than the App Sandbox, an entitlement on any other code, another XPC service,
and a decoder of another id or place. Builds small ad hoc signed bundles; no
signing identity or network is needed."""
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("check_bundle_entitlements.sh")
DECODER_ID = "dev.example.app.image-decoder"
SANDBOX = {"com.apple.security.app-sandbox": True}


def binary(path):
    """A tiny Mach-O executable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path.with_suffix(".c")
    source.write_text("int main(void) { return 0; }\n", encoding="utf-8")
    subprocess.run(["clang", "-o", str(path), str(source)], check=True)
    source.unlink()


class BundleEntitlementTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def sign(self, target, entitlements=None, identifier=None):
        command = ["codesign", "--force", "--sign", "-"]
        if entitlements is not None:
            file = self.root / f"ent-{len(list(self.root.glob('ent-*')))}.plist"
            file.write_bytes(plistlib.dumps(entitlements))
            command += ["--entitlements", str(file)]
        if identifier:
            command += ["--identifier", identifier]
        subprocess.run(command + [str(target)], check=True, capture_output=True)

    def service(self, app, name="H3cAppImageDecoder", bundle_id=DECODER_ID, entitlements=SANDBOX,
                folder="Contents/XPCServices"):
        xpc = app / folder / f"{name}.xpc"
        binary(xpc / "Contents/MacOS" / name)
        (xpc / "Contents/Info.plist").write_bytes(plistlib.dumps({
            "CFBundleIdentifier": bundle_id, "CFBundleExecutable": name, "CFBundlePackageType": "XPC!",
            "XPCService": {"ServiceType": "Application"}}))
        self.sign(xpc, entitlements)
        return xpc

    def app(self, **decoder):
        app = self.root / "Test.app"
        shutil.rmtree(app, ignore_errors=True)
        binary(app / "Contents/MacOS/Test")
        binary(app / "Contents/Frameworks/Helper")
        self.sign(app / "Contents/Frameworks/Helper")
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
            "CFBundleIdentifier": "dev.example.app", "CFBundleExecutable": "Test"}))
        self.service(app, **decoder)
        return app

    def check(self, app, env=None):
        return subprocess.run(["/bin/sh", str(SCRIPT), str(app), DECODER_ID], capture_output=True, text=True, env=env)

    def assertPasses(self, app):
        result = self.check(app)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assertRefuses(self, app, what):
        result = self.check(app)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(what, result.stdout)

    def test_the_decoder_with_exactly_the_sandbox_passes(self):
        app = self.app()
        self.sign(app)
        self.assertPasses(app)

    def test_more_than_the_sandbox_is_refused(self):
        app = self.app(entitlements={**SANDBOX, "com.apple.security.network.client": True})
        self.sign(app)
        self.assertRefuses(app, "H3cAppImageDecoder: entitlements")
        app = self.app(entitlements={**SANDBOX, "com.apple.security.files.user-selected.read-only": True})
        self.sign(app)
        self.assertRefuses(app, "H3cAppImageDecoder: entitlements")

    def test_a_decoder_without_the_sandbox_is_refused(self):
        app = self.app(entitlements=None)
        self.sign(app)
        self.assertRefuses(app, "H3cAppImageDecoder: entitlements ''")

    def test_an_entitlement_on_other_code_is_refused(self):
        app = self.app()
        self.sign(app / "Contents/Frameworks/Helper", {"com.apple.security.cs.disable-library-validation": True})
        self.sign(app)
        self.assertRefuses(app, "Contents/Frameworks/Helper: entitlements")
        app = self.app()
        self.sign(app, {"com.apple.security.cs.allow-jit": True})
        self.assertRefuses(app, "Contents/MacOS/Test: entitlements")

    def test_entitlements_that_cannot_be_converted_are_refused(self):
        # What codesign printed decides, not its conversion to JSON: with a
        # plutil that cannot convert it (a value JSON has no form for), code
        # with entitlements still fails, and so does the decoder.
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "plutil").write_text("#!/bin/sh\necho 'cannot convert' >&2\nexit 1\n", encoding="utf-8")
        (bin_dir / "plutil").chmod(0o755)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        app = self.app()
        self.sign(app / "Contents/Frameworks/Helper", {"com.apple.security.cs.allow-jit": True})
        self.sign(app)
        result = self.check(app, env=env)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("Contents/Frameworks/Helper: entitlements", result.stdout)
        self.assertIn("Contents/XPCServices/H3cAppImageDecoder.xpc/Contents/MacOS/H3cAppImageDecoder: entitlements", result.stdout)

    def test_code_with_a_space_or_wildcard_in_its_name_is_checked(self):
        for name in ("Extra Helper", "Helper *", "[ab]Helper"):
            with self.subTest(name=name):
                app = self.app()
                binary(app / "Contents/Frameworks" / name)
                self.sign(app / "Contents/Frameworks" / name, {"com.apple.security.cs.allow-jit": True})
                self.sign(app)
                self.assertRefuses(app, f"Contents/Frameworks/{name}: entitlements")
                app = self.app()
                binary(app / "Contents/Frameworks" / name)
                self.sign(app / "Contents/Frameworks" / name)
                self.sign(app)
                self.assertPasses(app)

    def test_a_file_name_with_a_line_break_is_refused(self):
        app = self.app()
        (app / "Contents/Resources").mkdir(parents=True, exist_ok=True)
        (app / "Contents/Resources/two\nlines").write_text("x", encoding="utf-8")
        self.assertRefuses(app, "line break")

    def test_another_xpc_service_is_refused(self):
        app = self.app()
        self.service(app, name="Other", bundle_id="dev.example.app.other", entitlements=None)
        self.sign(app)
        self.assertRefuses(app, "XPC services")
        app = self.app()
        self.service(app, name="Downloader", bundle_id="dev.example.downloader", entitlements=None,
                     folder="Contents/Frameworks/Some.framework/XPCServices")
        self.assertRefuses(app, "XPC services")  # (the app itself left unsigned: not a real framework)

    def test_another_id_or_place_is_refused(self):
        app = self.app(bundle_id="dev.example.other")
        self.sign(app)
        self.assertRefuses(app, "decoder bundle id")
        app = self.app(folder="Contents/Resources")
        self.sign(app)
        self.assertRefuses(app, "XPC services")


if __name__ == "__main__":
    unittest.main()
