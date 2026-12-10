#!/bin/sh
# Packages "H3cApp Prompt Helper.app" (already built by package_app.sh) into a
# compressed .dmg with a drag-to-Applications shortcut, as H3cApp's
# native/H3Spike/make_dmg.sh does. hdiutil only.
#
#   H3C_SIGN_IDENTITY=… H3C_NOTARY_PROFILE=… ./make_dmg.sh
set -eu

work="${H3PS_BUILD_DIR:-$HOME/H3cApp-models/prompt-helper-build}"
app_bundle="$work/H3cApp Prompt Helper.app"

if [ ! -d "$app_bundle" ]; then
    echo "\"H3cApp Prompt Helper.app\" not found in $work - run ./package_app.sh first" >&2
    exit 1
fi

version=$(defaults read "$app_bundle/Contents/Info" CFBundleShortVersionString 2>/dev/null || echo "0.0.0")
dmg_path="$work/H3cApp-Prompt-Helper-$version.dmg"

staging_dir=$(mktemp -d)
trap 'rm -rf "$staging_dir"' EXIT

cp -R "$app_bundle" "$staging_dir/"
ln -s /Applications "$staging_dir/Applications"

rm -f "$dmg_path"
hdiutil create -volname "H3cApp Prompt Helper" -srcfolder "$staging_dir" -ov -format UDZO "$dmg_path"

if [ -n "${H3C_SIGN_IDENTITY:-}" ]; then
    codesign --force --sign "$H3C_SIGN_IDENTITY" "$dmg_path"
    if [ -n "${H3C_NOTARY_PROFILE:-}" ]; then
        xcrun notarytool submit "$dmg_path" --keychain-profile "$H3C_NOTARY_PROFILE" --wait
        xcrun stapler staple "$dmg_path"
    fi
fi

echo "Created $dmg_path"
