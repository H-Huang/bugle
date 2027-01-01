#!/usr/bin/env bash
# Packages a macOS `.app` bundle into a polished, Retina-sharp drag-to-Applications
# `.dmg` using `dmgbuild` (which generates Finder's `.DS_Store` directly without
# needing Finder/AppleScript UI scripting — works identically locally and on CI).
#
# Usage:
#   ./scripts/build-macos-dmg.sh \
#     --app target/release/bundle/macos/Bugle.app \
#     --output target/release/bundle/dmg/Bugle_0.1.0_aarch64.dmg \
#     [--volume-name Bugle]

set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: build-macos-dmg.sh must be run on macOS." >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_PATH=""
OUTPUT_DMG=""
VOLUME_NAME="Bugle"
BG_1X="${ROOT_DIR}/apps/desktop/src-tauri/icons/dmg-background.png"
BG_2X="${ROOT_DIR}/apps/desktop/src-tauri/icons/dmg-background@2x.png"
CUSTOM_BG=0
ICON_PATH="${ROOT_DIR}/apps/desktop/src-tauri/icons/icon.icns"
SETTINGS_FILE="${ROOT_DIR}/scripts/dmgbuild-settings.py"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --app)
      APP_PATH="$2"
      shift 2
      ;;
    --output)
      OUTPUT_DMG="$2"
      shift 2
      ;;
    --volume-name)
      VOLUME_NAME="$2"
      shift 2
      ;;
    --background-1x)
      BG_1X="$2"
      CUSTOM_BG=1
      shift 2
      ;;
    --background-2x)
      BG_2X="$2"
      CUSTOM_BG=1
      shift 2
      ;;
    --icon)
      ICON_PATH="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 --app <path/to/Bugle.app> --output <path/to/output.dmg> [--volume-name Bugle]"
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$1'" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$APP_PATH" || -z "$OUTPUT_DMG" ]]; then
  echo "Error: --app and --output are required." >&2
  exit 1
fi

if [[ ! -d "$APP_PATH" ]]; then
  echo "Error: app bundle not found at $APP_PATH" >&2
  exit 1
fi

if [[ ! -f "$BG_1X" ]]; then
  echo "Error: DMG background not found at $BG_1X" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bugle-dmg-build.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

# When Developer ID signing is configured and no custom background was supplied,
# render the clean signed variant without the unsigned quarantine hint.
if [[ -n "${APPLE_SIGNING_IDENTITY:-}" && "$CUSTOM_BG" -eq 0 && -f "${ROOT_DIR}/scripts/generate-dmg-background.swift" ]] && command -v swift >/dev/null 2>&1; then
  swift "${ROOT_DIR}/scripts/generate-dmg-background.swift" --signed --out-dir "$TMP_DIR" >/dev/null
  BG_1X="${TMP_DIR}/dmg-background.png"
  BG_2X="${TMP_DIR}/dmg-background@2x.png"
fi

# Combine 1x + 2x PNGs into a single macOS HiDPI multi-representation TIFF so Finder
# displays crisp 2x Retina artwork without scaling or cropping on non-Retina displays.
BG_FINAL="$BG_1X"
if [[ -f "$BG_2X" ]] && command -v tiffutil >/dev/null 2>&1; then
  BG_TIFF="${TMP_DIR}/dmg-background.tiff"
  tiffutil -cathidpicheck "$BG_1X" "$BG_2X" -out "$BG_TIFF" >/dev/null
  BG_FINAL="$BG_TIFF"
fi

mkdir -p "$(dirname "$OUTPUT_DMG")"
rm -f "$OUTPUT_DMG"

# Resolve dmgbuild runner (explicit override -> PATH -> python3 module -> uvx).
DMGBUILD_CMD=()
if [[ -n "${DMGBUILD_BIN:-}" && -x "${DMGBUILD_BIN}" ]]; then
  DMGBUILD_CMD=("${DMGBUILD_BIN}")
elif command -v dmgbuild >/dev/null 2>&1; then
  DMGBUILD_CMD=("dmgbuild")
elif python3 -c "import dmgbuild" >/dev/null 2>&1; then
  DMGBUILD_CMD=("python3" "-m" "dmgbuild")
elif command -v uvx >/dev/null 2>&1; then
  DMGBUILD_CMD=("uvx" "--from" "dmgbuild==2.0.0" "dmgbuild")
else
  echo "Error: dmgbuild not found. Install with 'pip install dmgbuild' or ensure 'uvx' is available." >&2
  exit 1
fi

echo "==> Building macOS DMG: ${OUTPUT_DMG}"
echo "    App:        ${APP_PATH}"
echo "    Background: ${BG_FINAL}"
echo "    Volume:     ${VOLUME_NAME}"

"${DMGBUILD_CMD[@]}" \
  -s "$SETTINGS_FILE" \
  -D "app=${APP_PATH}" \
  -D "background=${BG_FINAL}" \
  -D "icon=${ICON_PATH}" \
  "$VOLUME_NAME" \
  "$OUTPUT_DMG"

if [[ ! -f "$OUTPUT_DMG" ]]; then
  echo "Error: dmgbuild completed without creating $OUTPUT_DMG" >&2
  exit 1
fi

# Sign the DMG itself if a Developer ID signing identity is configured (Bugle.app
# inside the DMG was already signed/notarized by Tauri when Apple secrets are set).
if [[ -n "${APPLE_SIGNING_IDENTITY:-}" ]]; then
  echo "==> Signing DMG with identity: ${APPLE_SIGNING_IDENTITY}"
  codesign --force --sign "${APPLE_SIGNING_IDENTITY}" --timestamp "$OUTPUT_DMG"
fi

SIZE_MB="$(awk -v bytes="$(stat -f%z "$OUTPUT_DMG")" 'BEGIN { printf "%.2f", bytes / 1048576 }')"
echo "==> Created polished macOS DMG: ${OUTPUT_DMG} (${SIZE_MB} MB)"
