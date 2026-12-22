# Release tools: the DMG checks and the update feed

From the first version with Sparkle (build 51 or later), a release publishes
the DMG and a signed `docs/appcast.xml`. Order of
[the spec](../../docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md) 6.5–6.6:

1. **Build, sign, notarize, check.** In `native/H3Spike`, with `CCV_DIR`,
   `H3C_SIGN_IDENTITY`, `H3C_NOTARY_PROFILE`, the release public key
   `H3C_SPARKLE_PUBLIC_KEY=pD+zdbg0EevPjt69Ii1Y3kwyvmtdgJMM3IUxplNsqsc=` and
   `H3C_RELEASE_ENV` (the reviewed profile of the release Mac, written once
   by `macos_release_environment.sh --record`): `./package_app.sh`, then
   `./make_dmg.sh`. After notarizing the DMG, `make_dmg.sh` runs
   `verify_dmg.sh`, which mounts the DMG read-only, checks the DMG and a copy
   of its app (stapled tickets, Gatekeeper, `syspolicy_check`, `codesign
   --deep --strict`, each Sparkle helper's Team ID, hardened runtime,
   timestamp and no entitlements, the update keys of Info.plist; the one
   exception is the image decoder XPC service for API uploads, which must
   have exactly the App Sandbox, see `check_bundle_entitlements.sh`) and writes
   `.build/verify/verify-<sha256>.{log,json}`. Any failure stops here.
2. **Feed.** Release notes as two HTML fragments (Japanese and English).
   ```sh
   python3 tools/release/make_appcast.py --dmg native/H3Spike/.build/H3cApp-X.dmg \
       --verify-dir native/H3Spike/.build/verify --severity normal \
       --notes-ja notes-ja.html --notes-en notes-en.html \
       --previous docs/appcast.xml --output docs/appcast.xml
   ```
   `--initial` instead of `--previous` for the very first feed. `--severity`
   is `normal`, `important` or `security` (a new fix: also
   `--security-summary-ja` and `--security-summary-en`). An earlier fix's
   boundary and summaries are carried into the new item. The script refuses
   a DMG without a passing check, signs the enclosure from the DMG's bytes,
   runs `check_appcast.py` against the last published feed, and signs the
   feed with Sparkle's `sign_update` (key from the login keychain, account
   `dev.kamahara.h3c-app`). Do not edit the output afterwards.
3. **Publish** the GitHub release with the DMG first, then the site commit
   with `docs/appcast.xml`.
4. **Check what users get:** `sh tools/release/verify_published.sh
   docs/appcast.xml native/H3Spike/.build/H3cApp-X.dmg` compares the served
   feed and DMG with the local bytes and checks the served feed's signature.

## Keep the Creation Setup Guide in step

Every release, and every change that touches models, settings or presets,
also checks the Creation Setup Guide (制作設定ガイド), so that it never
recommends something the app no longer does:

- **The guide's data**: the four setups and the per-Mac table
  (`CreationGuide*.swift`; the spec, chapter 「4つの設定」), sizes,
  file names and checksums of what it downloads, the times it estimates,
  and what each setup can make. A new model, quantization, encoder, add-on
  model, compute mode or attention option means deciding whether a setup
  changes; a removed or renamed one must leave no setup pointing at it.
- **The guide's text**: card texts, 「なぜこの設定？」, the license notes,
  and the new-feature card in `Tutorial.swift` (ja and en strings).
- **The site page** `docs/creation-guide.html` and `docs/en/creation-guide.html`
  (tables, button names, screenshots `docs/assets/images/app-guide-*.jpg`),
  and the pages that link to it (getting-started, choose-model, settings,
  faq, gguf, index).
- **The Help menu** (`AppMenus.swift`) still opens the right page.

A combination not tried on a real Mac stays marked 「未確認」 (Untested).

## The EdDSA keys

The private keys are only in the release Mac's login keychain (accounts
`dev.kamahara.h3c-app` and, for tests, `dev.kamahara.h3c-app.updtest`). Keep
an offline copy of the release key, done by the release owner:

```sh
generate_keys --account dev.kamahara.h3c-app -x h3c-sparkle-release-key.txt
```

(`generate_keys` is next to `sign_update`, in `${TMPDIR}H3cApp-build-scratch/
artifacts/sparkle/Sparkle/bin/`.) Put the file in encrypted storage and
delete the plain copy. To bring it back: `generate_keys --account
dev.kamahara.h3c-app -f h3c-sparkle-release-key.txt`, then `generate_keys
--account dev.kamahara.h3c-app -p` must print the public key above. If the
key is lost, the next version goes out only as a signed, notarized DMG
(users install it by hand), with a new key.

## Tests

```sh
python3 -m unittest discover -s tools/release -p 'test_*.py' -v
```

A test feed uses `--test`, the test key's account and a local URL; it
accepts a DMG that was not notarized and refuses the release key and the
release download host.
