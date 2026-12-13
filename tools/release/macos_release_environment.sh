#!/bin/sh
# Record the macOS environment used for Gatekeeper checks, or compare it with
# a reviewed profile. No signing key or network access is needed.
set -eu
export LC_ALL=C

usage() {
    echo "usage: sh $0 --record | --expect PROFILE" >&2
    exit 2
}
case "$#:${1-}" in
    1:--record) ;;
    2:--expect) test -r "$2" || { echo "cannot read profile: $2" >&2; exit 2; } ;;
    *) usage ;;
esac

if [ "$(uname -s)" != Darwin ]; then
    echo "release environment check requires macOS 15 or later" >&2
    exit 1
fi

os_version=$(sw_vers -productVersion)
os_major=${os_version%%.*}
if [ "$os_major" -lt 15 ]; then
    echo "macOS 15 or later required, found $os_version" >&2
    exit 1
fi
os_build=$(sw_vers -buildVersion)
arch=$(uname -m)
clang_path=$(xcrun --find clang)
sdk_version=$(xcrun --sdk macosx --show-sdk-version)
policy_path=$(command -v syspolicy_check) || {
    echo "syspolicy_check is missing from the release environment" >&2
    exit 1
}
echo "selected clang: $clang_path; policy checker: $policy_path" >&2

case "$clang_path" in
    */CommandLineTools/usr/bin/clang)
        package_info=$(pkgutil --pkg-info=com.apple.pkg.CLTools_Executables)
        version=$(printf '%s\n' "$package_info" | awk '$1 == "version:" { print $2 }')
        test -n "$version" || { echo "missing Command Line Tools version" >&2; exit 1; }
        toolchain="Command Line Tools $version"
        ;;
    *) toolchain=$(xcodebuild -version) ;;
esac
profile() {
    printf 'macOS=%s\nbuild=%s\narchitecture=%s\nmacOS_SDK=%s\ntoolchain:\n%s\n' \
        "$os_version" "$os_build" "$arch" "$sdk_version" "$toolchain"
}
profile
if [ "$1" = --expect ]; then
    profile | diff -u "$2" -
fi
