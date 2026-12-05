#!/bin/zsh
# Builds "Boolean Spam Bot.app", a native Mac window around the demo, into dist/.
#
#   macapp/build.sh            build only
#   macapp/build.sh --install  build, then copy it to /Applications
#
# The app runs the bot from this project folder (app.py with the .venv Python),
# so rebuild it if you move the folder.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="$PWD"
NAME="Boolean Spam Bot"
APP="dist/$NAME.app"
BUILD="build/macapp"
TARGET="$(uname -m)-apple-macos13.0"

if [ ! -x .venv/bin/python ]; then
  echo "Setting up Python packages (about a minute)..."
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi

rm -rf "$APP" "$BUILD"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$BUILD"

echo "Compiling the app..."
swiftc -O -target "$TARGET" -o "$APP/Contents/MacOS/BooleanSpamBot" macapp/main.swift

echo "Drawing the icon..."
swiftc -O -target "$TARGET" -o "$BUILD/make_icon" macapp/make_icon.swift
"$BUILD/make_icon" "$BUILD/AppIcon.iconset"
iconutil -c icns "$BUILD/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"

sed "s|__PROJECT_PATH__|$PROJECT|" macapp/Info.plist > "$APP/Contents/Info.plist"
codesign --force --sign - "$APP" >/dev/null 2>&1
echo "Built $APP"

if [[ "${1:-}" == "--install" ]]; then
  DEST="/Applications"
  [ -w "$DEST" ] || DEST="$HOME/Applications"
  mkdir -p "$DEST"
  rm -rf "$DEST/$NAME.app"
  ditto "$APP" "$DEST/$NAME.app"
  echo "Installed to $DEST/$NAME.app"
fi
