#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="debug"
PRODUCT_NAME="Bugle Debug"
BUNDLE_ID="com.bugle.desktop.debug"
if [[ "${1:-}" == "--release" ]]; then
  MODE="release"
  PRODUCT_NAME="Bugle"
  BUNDLE_ID="com.bugle.desktop"
fi

# Target macOS 13.0+ (Ventura / Sonoma / Sequoia / Tahoe) so native Objective-C / C++
# objects (whisper.cpp, macos_native.m) run cleanly on older Macs instead of being
# stamped with the build host's newer macOS SDK version.
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"

echo "==> Building ${PRODUCT_NAME}.app ($MODE, id=$BUNDLE_ID, MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET)..."
if [[ "$MODE" == "release" ]]; then
  cargo build --release -p hud-llm-worker --bin bugle-llm
  LLM_WORKER_BIN="$ROOT_DIR/target/release/bugle-llm"
  pnpm --filter desktop tauri build --bundles app
  APP_PATH="$ROOT_DIR/target/release/bundle/macos/${PRODUCT_NAME}.app"
else
  cargo build -p hud-llm-worker --bin bugle-llm
  LLM_WORKER_BIN="$ROOT_DIR/target/debug/bugle-llm"
  pnpm --filter desktop tauri build --debug --bundles app \
    --config "{\"productName\":\"${PRODUCT_NAME}\",\"identifier\":\"${BUNDLE_ID}\"}"
  APP_PATH="$ROOT_DIR/target/debug/bundle/macos/${PRODUCT_NAME}.app"
fi

if [[ ! -d "$APP_PATH" ]]; then
  echo "Error: expected app bundle not found at $APP_PATH" >&2
  exit 1
fi

if [[ -f "$LLM_WORKER_BIN" ]]; then
  echo "==> Bundling bugle-llm worker into ${APP_PATH}/Contents/MacOS/"
  cp "$LLM_WORKER_BIN" "${APP_PATH}/Contents/MacOS/bugle-llm"
  chmod +x "${APP_PATH}/Contents/MacOS/bugle-llm"
else
  echo "Error: expected LLM worker binary not found at $LLM_WORKER_BIN" >&2
  exit 1
fi

# Pick a stable code signing identity if available so macOS TCC permissions
# (Screen Recording, Microphone, Speech Recognition) persist across rebuilds.
SIGN_ID="${BUGLE_SIGNING_IDENTITY:-${COMPUTER_HUD_SIGNING_IDENTITY:-}}"
if [[ -z "$SIGN_ID" ]]; then
  if security find-identity -v -p codesigning 2>/dev/null | grep -q "Bugle Local Dev"; then
    SIGN_ID="Bugle Local Dev"
  elif security find-identity -v -p codesigning 2>/dev/null | grep -q "Computer HUD Local Dev"; then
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
  echo "==> Signing with persistent identity: $SIGN_ID (bundle id: $BUNDLE_ID)"
  codesign --force --deep --sign "$SIGN_ID" --identifier "$BUNDLE_ID" "$APP_PATH"
else
  echo "==> Signing ad-hoc (bundle id: $BUNDLE_ID)"
  codesign --force --deep --sign - --identifier "$BUNDLE_ID" "$APP_PATH"
  cat <<'EOF'

[Tip] To keep macOS Screen Recording & Microphone permissions across future rebuilds:
  1. Open Keychain Access -> Certificate Assistant -> Create a Certificate...
  2. Name: "Bugle Local Dev", Identity Type: Self Signed Root, Certificate Type: Code Signing.
  3. Re-run `./scripts/build-macos.sh` — it will automatically detect and sign with that cert.
EOF
fi

echo "==> Ready: $APP_PATH"
