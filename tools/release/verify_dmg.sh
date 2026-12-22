#!/bin/sh
# The distribution checks of docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md
# 6.6 on a final DMG, before any appcast may point at it.
#
#   sh tools/release/verify_dmg.sh DMG LOG_DIR [--expect-env PROFILE]
#       [--public-key KEY] [--feed-url URL] [--bundle-id ID]
#
# Every check runs even after one fails, so the log lists all problems. The
# log (LOG_DIR/verify-<sha256>.log) keeps each command, its output and its
# exit status; LOG_DIR/verify-<sha256>.json is the summary make_appcast.py
# reads. Exit 0 only when every check passed. The app checked is a copy made
# from the DMG mounted read-only, never the build folder's.
#
# The only code with an entitlement is the image decoder XPC service, with
# exactly the App Sandbox (check_bundle_entitlements.sh).
#
# Release defaults: bundle id dev.kamahara.h3c-app, the feed in Info.plist's
# SUFeedURL as shipped (https://junzokamahara.github.io/H3cApp/appcast.xml),
# and the release public key below. Test DMGs pass their own values.
set -u
export LC_ALL=C

release_key=pD+zdbg0EevPjt69Ii1Y3kwyvmtdgJMM3IUxplNsqsc=
release_feed=https://junzokamahara.github.io/H3cApp/appcast.xml
release_bundle=dev.kamahara.h3c-app

usage() {
    echo "usage: sh $0 DMG LOG_DIR [--expect-env PROFILE] [--public-key KEY] [--feed-url URL] [--bundle-id ID]" >&2
    exit 2
}
[ "$#" -ge 2 ] || usage
dmg=$1
log_dir=$2
shift 2
expect_env=
key=$release_key
feed=$release_feed
bundle=$release_bundle
while [ "$#" -gt 0 ]; do
    [ "$#" -ge 2 ] || usage
    case "$1" in
        --expect-env) expect_env=$2 ;;
        --public-key) key=$2 ;;
        --feed-url) feed=$2 ;;
        --bundle-id) bundle=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[ -f "$dmg" ] || { echo "no DMG at $dmg" >&2; exit 2; }
mkdir -p "$log_dir" || exit 2
script_dir=$(cd "$(dirname "$0")" && pwd)

sha=$(shasum -a 256 "$dmg" | awk '{ print $1 }')
length=$(stat -f %z "$dmg")
log="$log_dir/verify-$sha.log"
summary="$log_dir/verify-$sha.json"
rm -f "$summary"
: > "$log"
failures=0

note() {
    printf '%s\n' "$*" >> "$log"
}
# run NAME COMMAND...: runs it, logs output and status, counts a failure.
run() {
    name=$1
    shift
    note "== $name"
    note "\$ $*"
    "$@" >> "$log" 2>&1
    status=$?
    note "-> exit $status"
    if [ "$status" -ne 0 ]; then
        failures=$((failures + 1))
        echo "FAIL $name" >&2
    else
        echo "ok   $name" >&2
    fi
}
# check NAME EXPECTED ACTUAL
check() {
    note "== $1"
    note "expected: $2"
    note "actual:   $3"
    if [ "$2" = "$3" ]; then
        echo "ok   $1" >&2
    else
        failures=$((failures + 1))
        note "-> mismatch"
        echo "FAIL $1 (expected $2, got $3)" >&2
    fi
}

note "dmg: $dmg"
note "sha256: $sha"
note "length: $length"
note "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [ -n "$expect_env" ]; then
    run "release environment" sh "$script_dir/macos_release_environment.sh" --expect "$expect_env"
else
    note "== release environment: not compared (no --expect-env)"
    echo "note release environment not compared" >&2
fi
run "DMG stapled ticket" xcrun stapler validate "$dmg"
run "DMG Gatekeeper (open)" spctl -a -t open -vvv --context context:primary-signature "$dmg"

work=$(mktemp -d "${TMPDIR:-/tmp}"/h3c-verify.XXXXXX) || exit 2
mount="$work/mount"
mkdir "$mount"
cleanup() {
    hdiutil detach -quiet "$mount" 2>/dev/null
    rm -rf "$work"
}
trap cleanup EXIT INT TERM
run "DMG mounts read-only" hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$mount" "$dmg"
app="$work/check/H3cApp.app"
mkdir "$work/check"
run "copy the app out of the DMG" ditto "$mount/H3cApp.app" "$app"
hdiutil detach -quiet "$mount" 2>/dev/null

run "app signature (deep, strict)" codesign --verify --deep --strict --verbose=2 "$app"
run "app stapled ticket" xcrun stapler validate "$app"
run "app distribution policy" syspolicy_check distribution "$app"

plist="$app/Contents/Info.plist"
value() {
    /usr/libexec/PlistBuddy -c "Print :$1" "$plist" 2>/dev/null || echo "(missing)"
}
version=$(value CFBundleShortVersionString)
build=$(value CFBundleVersion)
minimum=$(value LSMinimumSystemVersion)
check "bundle id" "$bundle" "$(value CFBundleIdentifier)"
check "SUPublicEDKey" "$key" "$(value SUPublicEDKey)"
check "SUFeedURL" "$feed" "$(value SUFeedURL)"
check "SUEnableAutomaticChecks" false "$(value SUEnableAutomaticChecks)"
check "SUAllowsAutomaticUpdates" false "$(value SUAllowsAutomaticUpdates)"
check "SURequireSignedFeed" true "$(value SURequireSignedFeed)"
check "SUVerifyUpdateBeforeExtraction" true "$(value SUVerifyUpdateBeforeExtraction)"
check "SUSignedFeedFailureExpirationInterval" 0 "$(value SUSignedFeedFailureExpirationInterval)"
check "CFBundleVersion is an unsigned integer" yes \
    "$(printf '%s\n' "$build" | grep -Eqx '0|[1-9][0-9]*' && echo yes || echo no)"

sparkle="$app/Contents/Frameworks/Sparkle.framework"
check "Sparkle version" 2.10.1 "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$sparkle/Versions/B/Resources/Info.plist" 2>/dev/null)"
check "Sparkle Versions/B contents" "Autoupdate Headers Modules PrivateHeaders Resources Sparkle Updater.app _CodeSignature " \
    "$(cd "$sparkle/Versions/B" 2>/dev/null && ls | tr '\n' ' ')"
check "Sparkle has no XPC services" "" "$(find "$sparkle" -name '*.xpc' 2>/dev/null)"

# The one exception (GitHub issue #18 v1.1 rev. 3, 4.2): the image decoder
# XPC service, in its fixed place, with the app's bundle id + .image-decoder
# and exactly the App Sandbox; no entitlement on any other code, no other
# XPC service.
decoder="$app/Contents/XPCServices/H3cAppImageDecoder.xpc"
decoder_id="$bundle.image-decoder"
run "entitlements: only the image decoder's sandbox" sh "$script_dir/check_bundle_entitlements.sh" "$app" "$decoder_id"
decoder_ok=$([ "$status" -eq 0 ] && echo true || echo false)
check "image decoder: XPC bundle" "XPC!" \
    "$(/usr/libexec/PlistBuddy -c 'Print :CFBundlePackageType' "$decoder/Contents/Info.plist" 2>/dev/null)"
check "image decoder: Application service" Application \
    "$(/usr/libexec/PlistBuddy -c 'Print :XPCService:ServiceType' "$decoder/Contents/Info.plist" 2>/dev/null)"
check "image decoder: the app's version" "$version $build" \
    "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$decoder/Contents/Info.plist" 2>/dev/null) $(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$decoder/Contents/Info.plist" 2>/dev/null)"

team=$(codesign -dv "$app" 2>&1 | awk -F= '$1 == "TeamIdentifier" { print $2 }')
note "app team: $team"
[ -n "$team" ] && [ "$team" != "not set" ] || check "app has a Team ID" yes no
for target in "$decoder" "$sparkle/Versions/B/Autoupdate" "$sparkle/Versions/B/Updater.app" "$sparkle" "$app"; do
    name=${target#"$work/check/"}
    details=$(codesign -dv --verbose=2 "$target" 2>&1)
    note "== codesign -dv $name"
    note "$details"
    check "$name: team" "$team" "$(printf '%s\n' "$details" | awk -F= '$1 == "TeamIdentifier" { print $2 }')"
    check "$name: Developer ID Application" yes \
        "$(printf '%s\n' "$details" | grep -q '^Authority=Developer ID Application: ' && echo yes || echo no)"
    check "$name: hardened runtime" yes \
        "$(printf '%s\n' "$details" | grep -q '^CodeDirectory.*flags=0x[0-9a-f]*(.*runtime' && echo yes || echo no)"
    check "$name: secure timestamp" yes \
        "$(printf '%s\n' "$details" | grep -q '^Timestamp=' && echo yes || echo no)"
done

if [ "$failures" -eq 0 ]; then result=PASS; else result=FAIL; fi
note "RESULT $result ($failures failed) sha256 $sha"
cat > "$summary" <<EOF
{"result": "$result", "failures": $failures, "sha256": "$sha", "length": $length,
 "version": "$version", "build": "$build", "minimumSystemVersion": "$minimum",
 "bundleId": "$bundle", "publicKey": "$key", "feedURL": "$feed",
 "imageDecoder": {"bundleId": "$decoder_id", "entitlements": "com.apple.security.app-sandbox", "checked": $decoder_ok},
 "environmentCompared": $([ -n "$expect_env" ] && echo true || echo false)}
EOF
echo "$result: $failures failed; log $log" >&2
[ "$failures" -eq 0 ]
