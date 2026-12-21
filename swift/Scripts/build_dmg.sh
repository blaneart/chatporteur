#!/usr/bin/env bash
# Build the Apple Silicon installer without replacing a running dist/Chatporteur.app.
set -euo pipefail

scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$scripts/../.." && pwd)"
output="${DIST_DIR:-$repo/dist}"
work="$(mktemp -d)"
mount="$work/mounted"
stage="$work/installer"
name="Chatporteur-arm64.dmg"

cleanup() {
    if [[ -d "$mount/Chatporteur.app" ]]; then
        hdiutil detach "$mount" -quiet || return
    fi
    rm -rf "$work"
}
trap cleanup EXIT

mkdir -p "$stage" "$mount" "$output"
DIST_DIR="$stage" "$scripts/build_app.sh"
app="$stage/Chatporteur.app"
lipo -verify_arch arm64 "$app/Contents/MacOS/Chatporteur"
ln -s /Applications "$stage/Applications"
cp "$app/Contents/Resources/AppIcon.icns" "$stage/.VolumeIcon.icns"
SetFile -a C "$stage"

hdiutil create -volname Chatporteur -srcfolder "$stage" -fs HFS+ -format UDZO "$work/$name"
hdiutil verify "$work/$name"
hdiutil attach -readonly -nobrowse -mountpoint "$mount" "$work/$name"
codesign --verify --deep --strict --verbose=2 "$mount/Chatporteur.app"
[[ "$(readlink "$mount/Applications")" == /Applications ]]
cmp "$app/Contents/MacOS/Chatporteur" "$mount/Chatporteur.app/Contents/MacOS/Chatporteur"
hdiutil detach "$mount"

mv "$work/$name" "$output/$name"
(cd "$output" && shasum -a 256 "$name" > "$name.sha256")
echo "Built $output/$name"
