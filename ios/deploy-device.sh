#!/bin/zsh
# Build signed SkySolve.app and overwrite-install + launch on iPhone 15 Pro (USB or Wi-Fi).
# Usage on Mac:              cd ~/SkySolve/ios && ./deploy-device.sh
# Usage via interactive SSH: ssh -t imma@192.168.101.21 "cd ~/SkySolve/ios && ./deploy-device.sh"
# Usage from headless host (opens keychain prompt directly on Mac desktop):
#   ssh -o BatchMode=yes imma@192.168.101.21 "osascript -e 'tell application \"Terminal\"' -e 'activate' -e 'do script \"cd ~/SkySolve/ios && ./deploy-device.sh\"' -e 'end tell'"
set -euo pipefail
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$HOME/bin:$PATH"

TEAM="${SKYSOLVE_TEAM:-WVCX47V5PG}"
BUNDLE_ID="com.imabee.skysolve"
WANT_UDID="${SKYSOLVE_DEVICE_UDID:-00008130-000455D23A90001C}"
WANT_UUID="${SKYSOLVE_DEVICE_UUID:-5D0C987A-6642-5A4D-955B-CE91B1F32A9B}"
WANT_NAME="${SKYSOLVE_DEVICE_NAME:-iPhone 15 Pro}"

cd "$(dirname "$0")"
if ! security show-keychain-info ~/Library/Keychains/login.keychain-db >/dev/null 2>&1; then
  security unlock-keychain ~/Library/Keychains/login.keychain-db
fi

echo "⚙  Building SkySolve (team $TEAM, bundle $BUNDLE_ID)..."
xcodebuild \
  -project SkySolve.xcodeproj \
  -scheme SkySolve \
  -configuration Release \
  -destination "generic/platform=iOS" \
  -derivedDataPath "$HOME/SkySolve/ios/build" \
  -allowProvisioningUpdates \
  DEVELOPMENT_TEAM="$TEAM" \
  CODE_SIGN_STYLE=Automatic \
  build | tail -8

app="$HOME/SkySolve/ios/build/Build/Products/Release-iphoneos/SkySolve.app"
if [[ ! -d "$app" ]]; then
  echo "ERROR: SkySolve.app not found at $app" >&2
  exit 1
fi

resolve_udid() {
  local u
  u=$(idevice_id -l 2>/dev/null | head -1 || true)
  if [[ -n "${u:-}" ]]; then echo "$u"; return 0; fi
  u=$(idevice_id -n 2>/dev/null | head -1 || true)
  if [[ -n "${u:-}" ]]; then echo "$u"; return 0; fi
  echo "$WANT_UDID"
}

udid=$(resolve_udid)
transport="Wi-Fi/USB"
if idevice_id -l 2>/dev/null | grep -q "$udid"; then transport="USB"
elif idevice_id -n 2>/dev/null | grep -q "$udid"; then transport="Wi-Fi"
fi
echo "⚙  Target $udid ($transport)"

LAUNCH="${SKYSOLVE_LAUNCH:-1}"
if command -v ios-deploy >/dev/null 2>&1; then
  echo "⚙  Installing via ios-deploy (overwrite, launch=$LAUNCH)..."
  ios_flags=(--id "$udid" --bundle "$app")
  [[ "$LAUNCH" == "1" ]] && ios_flags+=(--justlaunch)
  if ios-deploy "${ios_flags[@]}" 2>&1 | tee /tmp/skysolve-ios-deploy.log | tail -25; then
    if grep -qE "InstallComplete|Installed package|Success|\[100%\]" /tmp/skysolve-ios-deploy.log 2>/dev/null; then
      echo "DEPLOYED SkySolve to $udid via ios-deploy ($transport)"
      exit 0
    fi
  fi
fi

echo "⚙  Trying CoreDevice devicectl..."
if xcrun devicectl device install app --device "$WANT_UUID" "$app" 2>&1; then
  if [[ "$LAUNCH" == "1" ]]; then
    xcrun devicectl device process launch --device "$WANT_UUID" "$BUNDLE_ID" 2>&1 || true
  fi
  echo "DEPLOYED SkySolve to $WANT_UUID via devicectl"
  exit 0
fi

echo "ERROR: iPhone deployment failed." >&2
exit 1
