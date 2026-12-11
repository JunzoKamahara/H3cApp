#!/bin/bash
# Builds "H3cApp Prompt Helper.app" (docs/plans/PROMPT_PLAN.ja.md H6): the helper,
# its templates, and the local LLM worker (tools/h3_llm_worker.c) with the
# Metal source it compiles at run time. No Python and no outside inference
# runtime: the worker is built from this repository's C and Metal code.
# H3cApp's own build (native/H3Spike/package_app.sh) does not depend on it.
#
#   CCV_DIR=…/ccv-mfa ./package_app.sh
#
# Everything is built outside this (synced) folder, in
# H3PS_BUILD_DIR (default ~/H3cApp-models/prompt-helper-build); the app is
# "$H3PS_BUILD_DIR/H3cApp Prompt Helper.app". Signing and notarization are
# opt-in, with the same variables as H3cApp:
#   H3C_SIGN_IDENTITY   "Developer ID Application: NAME (TEAMID)"
#   H3C_NOTARY_PROFILE  keychain profile from `notarytool store-credentials`
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
: "${CCV_DIR:?set CCV_DIR to the ccv-mfa checkout, as for H3cApp}"
work="${H3PS_BUILD_DIR:-$HOME/H3cApp-models/prompt-helper-build}"
mkdir -p "$work"

echo "Building the worker..."
make -C "$repo_root" -j8 CCV_DIR="$CCV_DIR" BUILD="$work/c" "$work/c/bin/h3_llm_worker" >/dev/null

echo "Building the app..."
swift build -c release --package-path "$script_dir" --scratch-path "$work/swift" >/dev/null
bin="$(swift build -c release --package-path "$script_dir" --scratch-path "$work/swift" --show-bin-path)"

app="$work/H3cApp Prompt Helper.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$bin/PromptStudio" "$app/Contents/MacOS/PromptStudio"
cp "$work/c/bin/h3_llm_worker" "$app/Contents/MacOS/h3_llm_worker"
# The worker names its shader source relatively; inside an .app the GPU
# code reads it from the bundle's Resources only (src/gpu/h3_gpu.m).
cp "$work/c/bin/h3_shaders.metal" "$app/Contents/Resources/h3_shaders.metal"
# Bundle.module looks in Contents/Resources first.
cp -R "$bin/PromptStudio_StudioCore.bundle" "$app/Contents/Resources/"
cp "$script_dir/Packaging/Info.plist" "$app/Contents/Info.plist"
cp "$script_dir/Packaging/AppIcon.icns" "$app/Contents/Resources/AppIcon.icns"
cp "$repo_root/LICENSE" "$app/Contents/Resources/LICENSE"
cp "$repo_root/THIRD_PARTY_NOTICES.md" "$app/Contents/Resources/THIRD_PARTY_NOTICES.md"
echo "Packaged $app"

if [ -n "${H3C_SIGN_IDENTITY:-}" ]; then
    echo "Signing with identity: $H3C_SIGN_IDENTITY"
    # The worker first, then the app around it.
    codesign --force --options runtime --timestamp --sign "$H3C_SIGN_IDENTITY" \
        "$app/Contents/MacOS/h3_llm_worker"
    codesign --force --options runtime --timestamp --sign "$H3C_SIGN_IDENTITY" "$app"
    codesign --verify --deep --strict --verbose=2 "$app"
    echo "Signed $app"

    if [ -n "${H3C_NOTARY_PROFILE:-}" ]; then
        zip_path="$work/H3cAppPromptHelper.zip"
        rm -f "$zip_path"
        ditto -c -k --keepParent "$app" "$zip_path"
        echo "Submitting for notarization (profile: $H3C_NOTARY_PROFILE)..."
        xcrun notarytool submit "$zip_path" --keychain-profile "$H3C_NOTARY_PROFILE" --wait
        xcrun stapler staple "$app"
        rm -f "$zip_path"
        echo "Notarized and stapled $app"
    fi
fi
