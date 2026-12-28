#!/usr/bin/env bash
# One-line macOS installer for Bugle.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/H-Huang/computer-hud/main/scripts/install-macos.sh | bash
#   ./scripts/install-macos.sh            # install latest release
#   ./scripts/install-macos.sh v0.1.0     # install a specific release tag

set -euo pipefail

REPO="${BUGLE_REPO:-${COMPUTER_HUD_REPO:-H-Huang/computer-hud}}"
APP_NAME="Bugle.app"
VERSION="${1:-latest}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: this installer is for macOS only." >&2
  exit 1
fi

MACOS_MAJOR="$(sw_vers -productVersion | awk -F. '{print $1}')"
if [[ -n "$MACOS_MAJOR" ]] && (( MACOS_MAJOR < 13 )); then
  echo "Error: Bugle requires macOS 13 (Ventura) or newer (detected $(sw_vers -productVersion))." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  arm64) ASSET_SUFFIX="_aarch64.dmg" ;;
  x86_64) ASSET_SUFFIX="_x64.dmg" ;;
  *)
    echo "Error: unsupported macOS architecture: $ARCH" >&2
    exit 1
    ;;
esac

if [[ "$VERSION" == "latest" ]]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
else
  API_URL="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
fi

echo "==> Looking up Bugle release (${VERSION}, ${ARCH})..."
RELEASE_JSON="$(curl -fsSL -H "Accept: application/vnd.github+json" "$API_URL" 2>/dev/null || true)"
if [[ -z "$RELEASE_JSON" ]]; then
  echo "Error: could not fetch release metadata from ${API_URL}." >&2
  echo "Check that a public GitHub Release exists for '${VERSION}', or build from source with 'pnpm build:macos:release'." >&2
  exit 1
fi

DMG_URL="$(
  printf '%s\n' "$RELEASE_JSON" \
    | grep -Eo '"browser_download_url"[[:space:]]*:[[:space:]]*"[^"]+"' \
    | sed -E 's/^"browser_download_url"[[:space:]]*:[[:space:]]*"([^"]+)"$/\1/' \
    | grep -F "$ASSET_SUFFIX" \
    | head -n 1
)"

if [[ -z "$DMG_URL" ]]; then
  echo "Error: no macOS installer matching '*${ASSET_SUFFIX}' was found in release '${VERSION}'." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d /tmp/bugle-install.XXXXXX)"
MOUNT_DIR="${TMP_DIR}/mnt"
DMG_PATH="${TMP_DIR}/bugle.dmg"
mkdir -p "$MOUNT_DIR"

cleanup() {
  if mount | grep -Fq " on ${MOUNT_DIR} "; then
    hdiutil detach "$MOUNT_DIR" -quiet || hdiutil detach "$MOUNT_DIR" -force -quiet || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "==> Downloading $(basename "$DMG_URL")..."
curl -fL --progress-bar "$DMG_URL" -o "$DMG_PATH"

echo "==> Mounting disk image..."
hdiutil attach "$DMG_PATH" -nobrowse -quiet -mountpoint "$MOUNT_DIR"

SRC_APP="${MOUNT_DIR}/${APP_NAME}"
if [[ ! -d "$SRC_APP" ]]; then
  SRC_APP="$(find "$MOUNT_DIR" -maxdepth 2 -name "*.app" -type d | head -n 1 || true)"
fi
if [[ -z "$SRC_APP" || ! -d "$SRC_APP" ]]; then
  echo "Error: could not locate ${APP_NAME} inside the downloaded DMG." >&2
  exit 1
fi

INSTALL_DIR="/Applications"
if [[ ! -w "$INSTALL_DIR" ]]; then
  INSTALL_DIR="${HOME}/Applications"
  mkdir -p "$INSTALL_DIR"
fi
DEST_APP="${INSTALL_DIR}/${APP_NAME}"

# Stop any running instance cleanly before replacing the bundle.
for running_app in "Bugle" "Computer HUD"; do
  if pgrep -xq "$running_app"; then
    echo "==> Closing running ${running_app}..."
    osascript -e "tell application \"${running_app}\" to quit" >/dev/null 2>&1 || true
    sleep 1
  fi
done

echo "==> Installing to ${DEST_APP}..."
rm -rf "$DEST_APP"
ditto "$SRC_APP" "$DEST_APP"

# Remove macOS download quarantine attribute so unsigned alpha builds open cleanly without Gatekeeper errors.
xattr -cr "$DEST_APP" 2>/dev/null || true

echo ""
echo "Installed Bugle to ${DEST_APP}."
echo "Launch it with:"
echo "  open \"${DEST_APP}\""
