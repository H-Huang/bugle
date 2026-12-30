#!/usr/bin/env bash
set -euo pipefail

# Launches `Bugle Debug.app` (`com.bugle.desktop.debug`) in a completely
# isolated temporary HOME directory with macOS TCC permissions reset, so you can manually
# test the true cold first-run onboarding flow (ungranted permissions, empty settings, no
# downloaded Whisper/LLM/VAD models, no voiceprint, no API keys) without touching your real
# `~/Library/Application Support/bugle` or `~/Library/Caches/bugle`.
#
# Usage:
#   ./scripts/test-cold-onboarding.sh              # Reset sandbox + TCC and launch (builds app if missing)
#   ./scripts/test-cold-onboarding.sh --rebuild    # Rebuild `Bugle Debug.app`, reset, and launch
#   ./scripts/test-cold-onboarding.sh --keep-models # Reset settings/voiceprint/TCC, keep sandbox models
#   ./scripts/test-cold-onboarding.sh --clean      # Stop debug app, wipe sandbox, and reset TCC (no launch)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_PATH="$ROOT_DIR/target/debug/bundle/macos/Bugle Debug.app"
BUNDLE_ID="com.bugle.desktop.debug"
SANDBOX="${BUGLE_COLD_SANDBOX:-${COMPUTER_HUD_COLD_SANDBOX:-/tmp/bugle-cold-first-run}}"
MARKER_FILE="/tmp/bugle-debug-sandbox-home"

CLEAN_ONLY=0
REBUILD=0
KEEP_MODELS=0

for arg in "$@"; do
  case "$arg" in
    --clean) CLEAN_ONLY=1 ;;
    --rebuild) REBUILD=1 ;;
    --keep-models) KEEP_MODELS=1 ;;
    -h|--help)
      sed -n '4,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)" >&2
      exit 2
      ;;
  esac
done

echo "==> Stopping any running Bugle Debug.app..."
pkill -f "Bugle Debug.app/Contents/MacOS/bugle-desktop" 2>/dev/null || true
pkill -f "Bugle Debug.app/Contents/MacOS/computer-hud-desktop" 2>/dev/null || true
pkill -f "Computer HUD Debug.app/Contents/MacOS/computer-hud-desktop" 2>/dev/null || true

echo "==> Resetting macOS TCC permissions for ${BUNDLE_ID}..."
tccutil reset All "$BUNDLE_ID" 2>/dev/null || true

if [[ "$CLEAN_ONLY" -eq 1 ]]; then
  echo "==> Removing sandbox directory and active marker: $SANDBOX"
  rm -rf "$SANDBOX" "$MARKER_FILE"
  echo "==> Cold onboarding debug state cleared."
  exit 0
fi

if [[ "$REBUILD" -eq 1 || ! -d "$APP_PATH" ]]; then
  "$ROOT_DIR/scripts/build-macos.sh"
fi

if [[ "$KEEP_MODELS" -eq 1 && -d "$SANDBOX" ]]; then
  echo "==> Resetting sandbox settings/state while keeping downloaded models in $SANDBOX..."
  rm -f \
    "$SANDBOX/Library/Application Support/bugle/settings.json" \
    "$SANDBOX/Library/Application Support/bugle/voiceprints.json" \
    "$SANDBOX/Library/Application Support/bugle/context.db" \
    "$SANDBOX/Library/Application Support/bugle/dashcam.db" \
    "$SANDBOX/Library/Application Support/bugle/activity-log.jsonl" \
    "$SANDBOX/Library/Application Support/bugle/dictation-traces.jsonl"
  rm -rf \
    "$SANDBOX/Library/Application Support/bugle/dashcam" \
    "$SANDBOX/Library/WebKit" \
    "$SANDBOX/Library/Preferences"
else
  echo "==> Creating fresh empty sandbox at $SANDBOX..."
  rm -rf "$SANDBOX"
fi

mkdir -p \
  "$SANDBOX/Library/Application Support/bugle" \
  "$SANDBOX/Library/Caches/bugle" \
  "$SANDBOX/Library/Preferences" \
  "$SANDBOX/Library/WebKit"

# Pre-create an empty secrets.json so cold runs skip legacy macOS Keychain migration.
printf '{}\n' > "$SANDBOX/Library/Application Support/bugle/secrets.json"
chmod 600 "$SANDBOX/Library/Application Support/bugle/secrets.json"

# Persist the active sandbox path so macOS System Settings ("Quit & Reopen" after granting
# Screen Recording) and `Restart HUD` re-attach `Bugle Debug.app` to `$SANDBOX`
# instead of falling back to the real `$HOME`. Removed automatically by `--clean`.
printf '%s\n' "$SANDBOX" > "$MARKER_FILE"

echo "==> Launching Bugle Debug.app with HOME=$SANDBOX..."
open -n --env "HOME=$SANDBOX" "$APP_PATH"
echo "==> Ready. Run './scripts/test-cold-onboarding.sh --clean' when finished to clear everything."
