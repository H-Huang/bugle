#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="debug"
if [[ "${1:-}" == "--release" ]]; then
  MODE="release"
fi

# Target macOS 13.0+ (Ventura / Sonoma / Sequoia / Tahoe) so native Objective-C / C++
# objects (whisper.cpp, macos_native.m) run cleanly on older Macs instead of being
# stamped with the build host's newer macOS SDK version.
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"

echo "==> Building Computer HUD.app ($MODE, MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET)..."
if [[ "$MODE" == "release" ]]; then
  pnpm --filter desktop tauri build --bundles app
  APP_PATH="$ROOT_DIR/target/release/bundle/macos/Computer HUD.app"
else
  pnpm --filter desktop tauri build --debug --bundles app
  APP_PATH="$ROOT_DIR/target/debug/bundle/macos/Computer HUD.app"
fi

if [[ ! -d "$APP_PATH" ]]; then
  echo "Error: expected app bundle not found at $APP_PATH" >&2
  exit 1
fi

# Pick a stable code signing identity if available so macOS TCC permissions
# (Screen Recording, Microphone, Speech Recognition) persist across rebuilds.
SIGN_ID="${COMPUTER_HUD_SIGNING_IDENTITY:-}"
if [[ -z "$SIGN_ID" ]]; then
  if security find-identity -v -p codesigning 2>/dev/null | grep -q "Computer HUD Local Dev"; then
    SIGN_ID="Computer HUD Local Dev"
  else
    # Fall back to the first available Apple Development certificate if present
    FIRST_DEV="$(security find-identity -v -p codesigning 2>/dev/null | awk -F'"' '/Apple Development|Developer ID Application/{print $2; exit}')"
    if [[ -n "$FIRST_DEV" ]]; then
      SIGN_ID="$FIRST_DEV"
    fi
  fi
fi

if [[ -n "$SIGN_ID" ]]; then
  echo "==> Signing with persistent identity: $SIGN_ID"
  codesign --force --deep --sign "$SIGN_ID" --identifier com.computerhud.desktop "$APP_PATH"
else
  echo "==> Signing ad-hoc (bundle id: com.computerhud.desktop)"
  codesign --force --deep --sign - --identifier com.computerhud.desktop "$APP_PATH"
  cat <<'EOF'

[Tip] To keep macOS Screen Recording & Microphone permissions across future rebuilds:
  1. Open Keychain Access -> Certificate Assistant -> Create a Certificate...
  2. Name: "Computer HUD Local Dev", Identity Type: Self Signed Root, Certificate Type: Code Signing.
  3. Re-run `./scripts/build-macos.sh` — it will automatically detect and sign with that cert.
EOF
fi

echo "==> Ready: $APP_PATH"
