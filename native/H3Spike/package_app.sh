#!/bin/sh
# Assembles H3cApp.app from a release build of the H3cApp SPM target.
# The app is named H3cApp everywhere the user sees it - the bundle folder,
# the executable inside it, Info.plist, the Application Support folder
# (renamed from h3c-app at first launch, see h3AppSupportDirectory). The
# bundle ID (dev.kamahara.h3c-app) and the UserDefaults keys keep the old
# spelling so existing settings, presets and permissions carry over.
set -eu

script_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
build_dir="$script_dir/.build"
app_bundle="$build_dir/H3cApp.app"
# This repo lives under ~/Documents, which Google Drive's desktop app
# watches/syncs by default; it periodically opens swift build's llbuild
# SQLite database (build.db) for that, and the resulting lock contention is
# what caused the "disk I/O error" below in practice, repeatably - not
# generic llbuild flakiness. Building to a scratch path outside that synced
# tree sidesteps it entirely (verified: reliable across many consecutive
# builds, vs. frequent failures at the in-tree default path).
scratch_dir="${TMPDIR:-/tmp}H3cApp-build-scratch"

# swift build's own llbuild database can still occasionally hit a transient
# "disk I/O error" writing its bookkeeping *after* compiling and linking
# have already succeeded, which still fails the process's exit code - so
# don't trust that exit code, and instead check for a freshly written
# binary below.
rm -f "$scratch_dir/release/H3cApp" "$scratch_dir/release/H3cAppImageDecoder"
swift build --package-path "$script_dir" --scratch-path "$scratch_dir" -c release || true
for product in H3cApp H3cAppImageDecoder; do
    if [ ! -x "$scratch_dir/release/$product" ]; then
        echo "swift build did not produce $scratch_dir/release/$product" >&2
        exit 1
    fi
done

# A libh3.a built with Issue #18's test capture (make ISSUE18_TRACE=1) is for
# ad hoc test builds only: never signed with a real identity.
if nm "$scratch_dir/release/H3cApp" 2>/dev/null | grep -q '_h3_trace_begin$' \
        && [ -n "${H3C_SIGN_IDENTITY:-}" ] && [ "$H3C_SIGN_IDENTITY" != - ]; then
    echo "this build has the Issue #18 test capture (make ISSUE18_TRACE=1): not signing it with $H3C_SIGN_IDENTITY" >&2
    exit 1
fi

rm -rf "$app_bundle"
mkdir -p "$app_bundle/Contents/MacOS" "$app_bundle/Contents/Resources"
cp "$scratch_dir/release/H3cApp" "$app_bundle/Contents/MacOS/H3cApp"
# The shader source is put together by `make libh3.a` (build/h3_shaders.metal).
cp "$repo_root/build/h3_shaders.metal" "$app_bundle/Contents/Resources/h3_shaders.metal"
cp "$script_dir/Packaging/AppIcon.icns" "$app_bundle/Contents/Resources/AppIcon.icns"
cp "$script_dir/Packaging/Info.plist" "$app_bundle/Contents/Info.plist"
# UI strings: one table per localization (see check_localizations.sh).
cp -R "$script_dir/Packaging/"*.lproj "$app_bundle/Contents/Resources/"
# License texts travel with the binary (BSD/MIT/Apache require it for
# binary redistribution). ccv's COPYING also carries the licenses of the
# third-party code ccv bundles, so it's included whenever ccv is linked in.
cp "$repo_root/LICENSE" "$app_bundle/Contents/Resources/LICENSE"
cp "$repo_root/THIRD_PARTY_NOTICES.md" "$app_bundle/Contents/Resources/THIRD_PARTY_NOTICES.md"
# Real-ESRGAN weights for 2倍に拡大 (tools/convert_realesrgan.py; BSD-3-Clause).
cp -R "$script_dir/Packaging/Upscalers" "$app_bundle/Contents/Resources/"
cp -R "$script_dir/Packaging/Previews" "$app_bundle/Contents/Resources/"
if [ -n "${CCV_DIR:-}" ]; then
    cp "$CCV_DIR/COPYING" "$app_bundle/Contents/Resources/ccv-COPYING.txt"
fi

# Sparkle, for app updates (AppUpdater.swift; docs/plans/
# CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md 6.5-6.6). ditto keeps the
# framework's symlinks. H3cApp is not sandboxed, so Sparkle's XPC services
# are not used: they are left out, and with them Downloader.xpc's
# entitlements. Anything else in the framework that this list does not
# expect stops the build (a new Sparkle version is checked by hand first).
sparkle="$app_bundle/Contents/Frameworks/Sparkle.framework"
mkdir -p "$app_bundle/Contents/Frameworks"
ditto "$scratch_dir/release/Sparkle.framework" "$sparkle"
rm -rf "$sparkle/XPCServices" "$sparkle/Versions/B/XPCServices"
sparkle_fail() {
    echo "Sparkle.framework: $1" >&2
    exit 1
}
sparkle_version=$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$sparkle/Versions/B/Resources/Info.plist")
[ "$sparkle_version" = 2.10.1 ] || sparkle_fail "version $sparkle_version, expected 2.10.1"
[ "$(readlink "$sparkle/Versions/Current")" = B ] || sparkle_fail "Versions/Current is not B"
[ "$(cd "$sparkle/Versions/B" && LC_ALL=C ls | tr '\n' ' ')" = "Autoupdate Headers Modules PrivateHeaders Resources Sparkle Updater.app _CodeSignature " ] \
    || sparkle_fail "unexpected contents of Versions/B"
[ "$(cd "$sparkle" && LC_ALL=C ls | tr '\n' ' ')" = "Autoupdate Headers Modules PrivateHeaders Resources Sparkle Updater.app Versions " ] \
    || sparkle_fail "unexpected top level"
for name in Autoupdate Headers Modules PrivateHeaders Resources Sparkle Updater.app; do
    [ "$(readlink "$sparkle/$name")" = "Versions/Current/$name" ] || sparkle_fail "$name is not a symlink into Versions/Current"
done
otool -l "$app_bundle/Contents/MacOS/H3cApp" | grep -q "path @executable_path/../Frameworks " \
    || { echo "H3cApp has no @executable_path/../Frameworks rpath" >&2; exit 1; }

# The image decoder for API uploads (GitHub issue #18 v1.1 rev. 3, 4.2): an
# XPC service that opens uploaded originals, in the App Sandbox with no
# other right. It is the one exception below: the only code in the bundle
# with an entitlement, and that one entitlement only
# (Packaging/ImageDecoder.entitlements). Without it the app takes no
# uploads.
decoder_name=H3cAppImageDecoder
decoder="$app_bundle/Contents/XPCServices/$decoder_name.xpc"
decoder_entitlements="$script_dir/Packaging/ImageDecoder.entitlements"
decoder_entitlements_json='{"com.apple.security.app-sandbox":true}'
mkdir -p "$decoder/Contents/MacOS"
cp "$scratch_dir/release/$decoder_name" "$decoder/Contents/MacOS/$decoder_name"
cp "$script_dir/Packaging/ImageDecoder-Info.plist" "$decoder/Contents/Info.plist"
[ "$(plutil -convert json -o - "$decoder_entitlements")" = "$decoder_entitlements_json" ] \
    || { echo "$decoder_entitlements: not exactly the App Sandbox" >&2; exit 1; }

# The update feed's public key, and for test builds another feed and bundle
# id (so their settings and skipped builds stay apart from the real app's):
#   H3C_SPARKLE_PUBLIC_KEY  the EdDSA public key (generate_keys -p); without
#                           it the app never checks for updates (dev builds)
#   H3C_SPARKLE_FEED_URL    a test feed instead of Info.plist's SUFeedURL
#   H3C_BUNDLE_ID           a test bundle id instead of dev.kamahara.h3c-app
#   H3C_VERSION, H3C_BUILD_NUMBER
#                           a test version and build (an update from A to B)
plist="$app_bundle/Contents/Info.plist"
if [ -n "${H3C_SPARKLE_PUBLIC_KEY:-}" ]; then
    /usr/libexec/PlistBuddy -c "Add :SUPublicEDKey string $H3C_SPARKLE_PUBLIC_KEY" "$plist"
fi
if [ -n "${H3C_SPARKLE_FEED_URL:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :SUFeedURL $H3C_SPARKLE_FEED_URL" "$plist"
fi
if [ -n "${H3C_BUNDLE_ID:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $H3C_BUNDLE_ID" "$plist"
fi
if [ -n "${H3C_VERSION:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $H3C_VERSION" "$plist"
fi
if [ -n "${H3C_BUILD_NUMBER:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleVersion $H3C_BUILD_NUMBER" "$plist"
fi
# The decoder: the app's bundle id with .image-decoder (the app looks for
# exactly that), and the app's version.
decoder_plist="$decoder/Contents/Info.plist"
app_id=$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$plist")
decoder_id="$app_id.image-decoder"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $decoder_id" "$decoder_plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$plist")" "$decoder_plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $(/usr/libexec/PlistBuddy -c "Print :CFBundleVersion" "$plist")" "$decoder_plist"
# A notarized build is a release: it must carry the key, the real feed and
# the real bundle id.
if [ -n "${H3C_NOTARY_PROFILE:-}" ]; then
    if [ -z "${H3C_SPARKLE_PUBLIC_KEY:-}" ] || [ -n "${H3C_SPARKLE_FEED_URL:-}${H3C_BUNDLE_ID:-}${H3C_VERSION:-}${H3C_BUILD_NUMBER:-}" ]; then
        echo "A release (H3C_NOTARY_PROFILE) needs H3C_SPARKLE_PUBLIC_KEY and none of the test settings (H3C_SPARKLE_FEED_URL, H3C_BUNDLE_ID, H3C_VERSION, H3C_BUILD_NUMBER)" >&2
        exit 1
    fi
fi

# What the bundle holds of the decoder, and nothing else of its kind.
decoder_fail() {
    echo "$decoder_name.xpc: $1" >&2
    exit 1
}
[ "$(cd "$app_bundle/Contents/XPCServices" && LC_ALL=C ls | tr '\n' ' ')" = "$decoder_name.xpc " ] \
    || decoder_fail "Contents/XPCServices holds something else"
[ "$(find "$app_bundle" -name '*.xpc' | wc -l | tr -d ' ')" = 1 ] || decoder_fail "another XPC service in the bundle"
[ "$(/usr/libexec/PlistBuddy -c "Print :CFBundlePackageType" "$decoder_plist")" = "XPC!" ] || decoder_fail "not an XPC bundle"
[ "$(/usr/libexec/PlistBuddy -c "Print :XPCService:ServiceType" "$decoder_plist")" = Application ] \
    || decoder_fail "not an Application service"

# Unsigned builds too get the decoder signed (ad hoc) with its sandbox: it
# decodes nothing outside it.
if [ -z "${H3C_SIGN_IDENTITY:-}" ]; then
    codesign --force --sign - --entitlements "$decoder_entitlements" "$decoder"
fi

echo "Packaged $app_bundle"

# Signing/notarization are opt-in via env vars so the plain dev build above
# stays untouched when they're unset.
#   H3C_SIGN_IDENTITY   "Developer ID Application: NAME (TEAMID)" - required to sign
#   H3C_NOTARY_PROFILE  keychain profile from `notarytool store-credentials` - required to notarize
if [ -n "${H3C_SIGN_IDENTITY:-}" ]; then
    echo "Signing with identity: $H3C_SIGN_IDENTITY"
    # Inside out, each with the hardened runtime and a secure timestamp:
    # the image decoder with its one entitlement, Sparkle's helpers, the
    # framework, then the app. Not --deep, which would sign the helpers with
    # the app's settings. None but the decoder gets entitlements.
    # An ad hoc "-" test signature gets neither runtime nor timestamp: with
    # the runtime, library validation refuses the ad hoc Sparkle framework
    # (no Team ID) and the app does not start (measured 2026-12-22).
    timestamp=--timestamp
    runtime="--options runtime"
    if [ "$H3C_SIGN_IDENTITY" = - ]; then
        timestamp=--timestamp=none
        runtime=
    fi
    # shellcheck disable=SC2086
    codesign --force $runtime "$timestamp" --sign "$H3C_SIGN_IDENTITY" \
        --entitlements "$decoder_entitlements" "$decoder"
    signed_targets="$sparkle/Versions/B/Autoupdate $sparkle/Versions/B/Updater.app $sparkle $app_bundle"
    for target in $signed_targets; do
        # shellcheck disable=SC2086
        codesign --force $runtime "$timestamp" --sign "$H3C_SIGN_IDENTITY" "$target"
    done
    codesign --verify --deep --strict --verbose=2 "$app_bundle"
    app_team=$(codesign -dv "$app_bundle" 2>&1 | awk -F= '$1 == "TeamIdentifier" { print $2 }')
    sh "$repo_root/tools/release/check_bundle_entitlements.sh" "$app_bundle" "$decoder_id" \
        || { echo "$app_bundle: entitlements are not exactly the decoder's sandbox" >&2; exit 1; }
    for target in $decoder $signed_targets; do
        details=$(codesign -dv "$target" 2>&1)
        team=$(printf '%s\n' "$details" | awk -F= '$1 == "TeamIdentifier" { print $2 }')
        [ "$team" = "$app_team" ] || { echo "$target: team $team, app $app_team" >&2; exit 1; }
        [ -z "$runtime" ] || printf '%s\n' "$details" | grep -q '^CodeDirectory.*flags=0x[0-9a-f]*(.*runtime' \
            || { echo "$target: no hardened runtime" >&2; exit 1; }
    done
    [ "$(codesign -dv "$decoder" 2>&1 | awk -F= '$1 == "Identifier" { print $2 }')" = "$decoder_id" ] \
        || { echo "$decoder: not signed as $decoder_id" >&2; exit 1; }
    echo "Signed $app_bundle"

    if [ -n "${H3C_NOTARY_PROFILE:-}" ]; then
        zip_path="$build_dir/H3cApp.zip"
        rm -f "$zip_path"
        ditto -c -k --keepParent "$app_bundle" "$zip_path"
        echo "Submitting for notarization (profile: $H3C_NOTARY_PROFILE)..."
        xcrun notarytool submit "$zip_path" --keychain-profile "$H3C_NOTARY_PROFILE" --wait
        xcrun stapler staple "$app_bundle"
        rm -f "$zip_path"
        echo "Notarized and stapled $app_bundle"
    fi
fi
