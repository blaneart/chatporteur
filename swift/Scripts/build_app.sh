#!/usr/bin/env bash
# Build, package and ad-hoc sign dist/Chatporteur.app.
#
#   swift/Scripts/build_app.sh            # → <repo>/dist/Chatporteur.app
#   DIST_DIR=/tmp/out swift/Scripts/build_app.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWIFT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$SWIFT_DIR/.." && pwd)"
DIST_DIR="${DIST_DIR:-$REPO_DIR/dist}"
APP="$DIST_DIR/Chatporteur.app"
# Changing this resets people's settings unless LegacySettings.swift copies them.
BUNDLE_ID="io.github.blaneart.chatporteur"
VERSION="${VERSION:-0.4.0}"
BUILD_NUMBER="${BUILD_NUMBER:-$(date +%Y%m%d%H%M)}"
MIN_MACOS="15.0"

echo "==> [1/4] swift build -c release --product Chatporteur"
cd "$SWIFT_DIR"
swift build -c release --product Chatporteur
BIN_DIR="$(swift build -c release --show-bin-path)"
BIN="$BIN_DIR/Chatporteur"
[[ -x "$BIN" ]] || { echo "error: missing $BIN" >&2; exit 1; }

echo "==> [2/4] Generating AppIcon.icns"
ICON_WORK="$(mktemp -d)"
trap 'rm -rf "$ICON_WORK"' EXIT
cp "$SCRIPT_DIR/generate_icon.swift" "$ICON_WORK/main.swift"
swiftc "$SWIFT_DIR/Sources/Chatporteur/Tabby.swift" "$ICON_WORK/main.swift" -o "$ICON_WORK/generate_icon"
"$ICON_WORK/generate_icon" "$ICON_WORK"

echo "==> [3/4] Assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/Chatporteur"
cp "$ICON_WORK/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
cp "$REPO_DIR/LICENSE" "$REPO_DIR/NOTICE" "$APP/Contents/Resources/"
# SwiftPM resource bundles (none today, but keep packaging future-proof)
for b in "$BIN_DIR"/*.bundle; do [[ -e "$b" ]] && cp -R "$b" "$APP/Contents/Resources/"; done
printf 'APPL????' > "$APP/Contents/PkgInfo"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key><string>en</string>
    <key>CFBundleExecutable</key><string>Chatporteur</string>
    <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleName</key><string>Chatporteur</string>
    <key>CFBundleDisplayName</key><string>Chatporteur</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundleVersion</key><string>$BUILD_NUMBER</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>LSMinimumSystemVersion</key><string>$MIN_MACOS</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
    <key>NSMicrophoneUsageDescription</key><string>Chatporteur types what you say. The audio stays on this Mac.</string>
    <key>NSPrincipalClass</key><string>NSApplication</string>
    <key>NSHumanReadableCopyright</key><string>Local Mistral 5 inference on Apple Silicon.</string>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key><true/>
        <key>NSExceptionDomains</key>
        <dict>
            <key>127.0.0.1</key>
            <dict>
                <key>NSExceptionAllowsInsecureHTTPLoads</key><true/>
                <key>NSIncludesSubdomains</key><false/>
            </dict>
            <key>localhost</key>
            <dict>
                <key>NSExceptionAllowsInsecureHTTPLoads</key><true/>
                <key>NSIncludesSubdomains</key><false/>
            </dict>
        </dict>
    </dict>
</dict>
</plist>
PLIST
plutil -lint "$APP/Contents/Info.plist" >/dev/null

echo "==> [4/4] Ad-hoc signing"
codesign --force --deep --sign - --timestamp=none "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"

echo
echo "Built $APP"
echo "Launch with: open \"$APP\""
