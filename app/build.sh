#!/bin/bash
# Builds "AI Detector.app" (native wrapper around server.py) and installs it to /Applications.
# The app runs the Python engine from this project folder, so keep the folder where it is.
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR="$(dirname "$APP_DIR")"
OUT="$APP_DIR/build/AI Detector.app"
rm -rf "$APP_DIR/build"; mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources"

# Workaround for a Command Line Tools bug: two modulemaps both define 'SwiftBridging'.
# A VFS overlay hides the duplicate for this build only (no system files touched).
FIX="$APP_DIR/build/toolchain-fix"; mkdir -p "$FIX"; : > "$FIX/empty.modulemap"
cat > "$FIX/overlay.yaml" <<YAML
{ "version": 0, "case-sensitive": "false", "roots": [
  { "type": "directory", "name": "/Library/Developer/CommandLineTools/usr/include/swift",
    "contents": [ { "type": "file", "name": "module.modulemap", "external-contents": "$FIX/empty.modulemap" } ] } ] }
YAML
SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX14.5.sdk
[ -d "$SDK" ] || SDK="$(xcrun --show-sdk-path)"
SWIFTFLAGS=(-sdk "$SDK" -vfsoverlay "$FIX/overlay.yaml" -Xcc -ivfsoverlay -Xcc "$FIX/overlay.yaml")

swiftc -O "${SWIFTFLAGS[@]}" "$APP_DIR/main.swift" -o "$OUT/Contents/MacOS/AI Detector" -framework Cocoa -framework WebKit

# icon
ICONSET="$APP_DIR/build/AppIcon.iconset"; mkdir -p "$ICONSET"
swiftc "${SWIFTFLAGS[@]}" "$APP_DIR/icon.swift" -o "$APP_DIR/build/make_icon" -framework Cocoa
"$APP_DIR/build/make_icon" "$APP_DIR/build/icon_1024.png"
for s in 16 32 128 256 512; do
  sips -z $s $s "$APP_DIR/build/icon_1024.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  d=$((s*2)); sips -z $d $d "$APP_DIR/build/icon_1024.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$OUT/Contents/Resources/AppIcon.icns"

cat > "$OUT/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>AI Detector</string>
  <key>CFBundleDisplayName</key><string>AI Detector</string>
  <key>CFBundleIdentifier</key><string>local.ai-detector</string>
  <key>CFBundleExecutable</key><string>AI Detector</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>AIDetectorHome</key><string>$HOME_DIR</string>
</dict></plist>
PLIST

codesign --force --deep -s - "$OUT"
if [ "${1:-}" != "--no-install" ]; then
  rm -rf "/Applications/AI Detector.app"
  cp -R "$OUT" /Applications/
  echo "Installed /Applications/AI Detector.app"
fi
