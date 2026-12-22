#!/bin/sh
# The one exception to "no entitlements" in H3cApp.app (GitHub issue #18
# v1.1 rev. 3, 4.2): the image decoder XPC service, at
# Contents/XPCServices/H3cAppImageDecoder.xpc, bundle id and signing
# identifier DECODER_ID, with exactly the App Sandbox. Every other piece of
# code in the bundle has none, and there is no other XPC service.
#
#   sh tools/release/check_bundle_entitlements.sh APP DECODER_ID
#
# Prints what it found, one line each; exit 0 only when all of it holds.
# Used by package_app.sh and verify_dmg.sh.
set -u
export LC_ALL=C
[ "$#" -eq 2 ] || { echo "usage: sh $0 APP DECODER_ID" >&2; exit 2; }
app=$1
decoder_id=$2
[ -d "$app/Contents" ] || { echo "no app at $app" >&2; exit 2; }
decoder_rel=Contents/XPCServices/H3cAppImageDecoder.xpc
decoder_exe="$decoder_rel/Contents/MacOS/H3cAppImageDecoder"
sandbox='{"com.apple.security.app-sandbox":true}'
failures=0
fail() {
    echo "FAIL $*"
    failures=$((failures + 1))
}

services=$(cd "$app" && find . -name '*.xpc' | sed 's|^\./||' | sort | tr '\n' ' ')
[ "$services" = "$decoder_rel " ] && echo "ok   XPC services: $decoder_rel" || fail "XPC services: '$services'"

plist="$app/$decoder_rel/Contents/Info.plist"
id=$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$plist" 2>/dev/null)
[ "$id" = "$decoder_id" ] && echo "ok   decoder bundle id $id" || fail "decoder bundle id '$id', expected $decoder_id"
signed=$(codesign -dv "$app/$decoder_rel" 2>&1 | awk -F= '$1 == "Identifier" { print $2 }')
[ "$signed" = "$decoder_id" ] && echo "ok   decoder signed as $signed" || fail "decoder signed as '$signed', expected $decoder_id"

# Every Mach-O file: entitlements only on the decoder, and exactly the sandbox.
# The names are read one per line, whole (spaces and wildcards included), so a
# name with a line break in it could not be read as one: such a file fails.
newline='
'
broken=$(cd "$app" && find . -name "*$newline*" | wc -l | tr -d ' ')
[ "$broken" -eq 0 ] || fail "$broken file name(s) with a line break in the bundle"
list=$(mktemp "${TMPDIR:-/tmp}/h3c-entitlements.XXXXXX") || exit 2
trap 'rm -f "$list"' EXIT
(cd "$app" && find . -type f | sed 's|^\./||' | sort) > "$list"
found_decoder=no
while IFS= read -r file; do
    [ -f "$app/$file" ] || continue # (part of a name with a line break: refused above)
    file -b "$app/$file" | grep -q '^Mach-O' || continue
    # What codesign printed decides; the JSON is only to compare and show it
    # (a value JSON has no form for converts to nothing, and still fails).
    xml=$(codesign -d --entitlements - --xml "$app/$file" 2>/dev/null)
    if [ -n "$xml" ]; then
        json=$(printf '%s' "$xml" | plutil -convert json -o - - 2>/dev/null) || json=
        shown=${json:-(not convertible to JSON)}
    else
        json=
        shown=
    fi
    if [ "$file" = "$decoder_exe" ]; then
        found_decoder=yes
        [ -n "$xml" ] && [ "$json" = "$sandbox" ] && echo "ok   $file: $json" || fail "$file: entitlements '$shown', expected $sandbox"
    else
        [ -z "$xml" ] && echo "ok   $file: no entitlements" || fail "$file: entitlements '$shown'"
    fi
done < "$list"
[ "$found_decoder" = yes ] || fail "no decoder executable at $decoder_exe"

[ "$failures" -eq 0 ]
