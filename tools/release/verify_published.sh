#!/bin/sh
# Step 5 of the publishing order (CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md 6.5):
# after publishing, fetch the feed and the DMG from where users get them and
# compare them with the final local bytes; check the served feed's signature.
#
#   sh tools/release/verify_published.sh FEED DMG [ACCOUNT]
#
# FEED and DMG are the local final files. The served copies are read from the
# feed's own URLs: https://junzokamahara.github.io/H3cApp/appcast.xml and the
# newest item's enclosure URL. ACCOUNT is the keychain account of the EdDSA
# key (default dev.kamahara.h3c-app); SIGN_UPDATE may name Sparkle's tool.
set -eu
export LC_ALL=C
[ "$#" -ge 2 ] || { echo "usage: sh $0 FEED DMG [ACCOUNT]" >&2; exit 2; }
feed=$1
dmg=$2
account=${3:-dev.kamahara.h3c-app}
sign_update=${SIGN_UPDATE:-${TMPDIR:-/tmp/}H3cApp-build-scratch/artifacts/sparkle/Sparkle/bin/sign_update}
feed_url=${FEED_URL:-https://junzokamahara.github.io/H3cApp/appcast.xml}
dmg_url=$(python3 -c '
import sys
from xml.dom import minidom
doc = minidom.parse(sys.argv[1])
item = doc.getElementsByTagName("item")[0]
print(item.getElementsByTagName("enclosure")[0].getAttribute("url"))' "$feed")

work=$(mktemp -d "${TMPDIR:-/tmp}"/h3c-published.XXXXXX)
trap 'rm -rf "$work"' EXIT
curl -fsSL --retry 3 -o "$work/appcast.xml" "$feed_url"
cmp "$feed" "$work/appcast.xml"
echo "ok   served feed = local final feed ($feed_url)"
"$sign_update" --account "$account" --verify "$work/appcast.xml"
echo "ok   served feed signature"
curl -fsSL --retry 3 -o "$work/download.dmg" "$dmg_url"
local_sha=$(shasum -a 256 "$dmg" | awk '{ print $1 }')
served_sha=$(shasum -a 256 "$work/download.dmg" | awk '{ print $1 }')
[ "$local_sha" = "$served_sha" ] || { echo "FAIL served DMG $served_sha, local $local_sha" >&2; exit 1; }
echo "ok   served DMG = local final DMG ($dmg_url, sha256 $served_sha)"
