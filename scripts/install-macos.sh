#!/usr/bin/env bash
# One-line macOS installer for Bugle.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-macos.sh | bash
#   ./scripts/install-macos.sh            # install latest stable release
#   ./scripts/install-macos.sh --beta     # install latest beta/RC prerelease
#   ./scripts/install-macos.sh --nightly  # install latest nightly prerelease
#   ./scripts/install-macos.sh v0.2.0     # install a specific release tag

set -euo pipefail

REPO="${BUGLE_REPO:-${COMPUTER_HUD_REPO:-H-Huang/bugle}}"
API_BASE="${BUGLE_API_BASE:-https://api.github.com}"
DOWNLOAD_BASE="${BUGLE_DOWNLOAD_BASE:-https://github.com}"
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
  x86_64)
    echo "Error: Bugle for macOS requires Apple Silicon (M1 or newer); Intel Macs (x86_64) are not supported." >&2
    exit 1
    ;;
  *)
    echo "Error: unsupported macOS architecture: $ARCH" >&2
    exit 1
    ;;
esac

# Resolve --beta / --nightly via their rolling updater manifest's version tag.
if [[ "$VERSION" == "--beta" || "$VERSION" == "beta" || "$VERSION" == "--nightly" || "$VERSION" == "nightly" ]]; then
  CHANNEL="${VERSION#--}"
  MANIFEST_URL="${DOWNLOAD_BASE}/${REPO}/releases/download/${CHANNEL}/latest.json"
  echo "==> Resolving latest ${CHANNEL} release..."
  MANIFEST_JSON="$(curl -fsSL "$MANIFEST_URL" 2>/dev/null || true)"
  RESOLVED_VER="$(
    printf '%s\n' "$MANIFEST_JSON" \
      | grep -Eo '"version"[[:space:]]*:[[:space:]]*"[^"]+"' \
      | head -n 1 \
      | sed -E 's/^"version"[[:space:]]*:[[:space:]]*"([^"]+)"$/\1/'
  )"
  if [[ -z "$RESOLVED_VER" ]]; then
    echo "Error: no published ${CHANNEL} release manifest found at ${MANIFEST_URL}." >&2
    exit 1
  fi
  VERSION="v${RESOLVED_VER#v}"
fi

if [[ "$VERSION" == "latest" ]]; then
  API_URL="${API_BASE}/repos/${REPO}/releases/latest"
else
  API_URL="${API_BASE}/repos/${REPO}/releases/tags/${VERSION}"
fi

echo "==> Looking up Bugle release (${VERSION}, ${ARCH})..."
RELEASE_JSON="$(curl -fsSL -H "Accept: application/vnd.github+json" "$API_URL" 2>/dev/null || true)"
if [[ -z "$RELEASE_JSON" ]]; then
  echo "Error: could not fetch release metadata from ${API_URL}." >&2
  echo "Check that a public GitHub Release exists for '${VERSION}', or build from source with 'pnpm build:macos:release'." >&2
  exit 1
fi

extract_download_url() {
  local pattern="$1"
  printf '%s\n' "$RELEASE_JSON" \
    | grep -Eo '"browser_download_url"[[:space:]]*:[[:space:]]*"[^"]+"' \
    | sed -E 's/^"browser_download_url"[[:space:]]*:[[:space:]]*"([^"]+)"$/\1/' \
    | grep -F "$pattern" \
    | head -n 1 || true
}

DMG_URL="$(extract_download_url "$ASSET_SUFFIX")"
if [[ -z "$DMG_URL" ]]; then
  echo "Error: no macOS installer matching '*${ASSET_SUFFIX}' was found in release '${VERSION}'." >&2
  exit 1
fi
CHECKSUMS_URL="$(extract_download_url "SHA256SUMS.txt")"

TMP_DIR="$(mktemp -d /tmp/bugle-install.XXXXXX)"
# Resolve symlinks (on macOS `/tmp` -> `/private/tmp`) so `MOUNT_DIR` matches the
# canonical mount path reported by `mount` and `hdiutil`.
TMP_DIR="$(cd "$TMP_DIR" && pwd -P)"
MOUNT_DIR="${TMP_DIR}/mnt"
DMG_NAME="$(basename "$DMG_URL")"
DMG_PATH="${TMP_DIR}/${DMG_NAME}"
MOUNTED=0
mkdir -p "$MOUNT_DIR"

detach_dmg() {
  if [[ "$MOUNTED" -eq 1 ]] || mount | grep -Fq " on ${MOUNT_DIR} "; then
    hdiutil detach "$MOUNT_DIR" -quiet 2>/dev/null \
      || hdiutil detach "$MOUNT_DIR" -force -quiet 2>/dev/null \
      || true
    MOUNTED=0
  fi
}

cleanup() {
  detach_dmg
  if mount | grep -Fq " on ${MOUNT_DIR} "; then
    # Never recurse `rm -rf` into an active read-only mount if detach was blocked.
    rm -f "$DMG_PATH" "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null || true
  else
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

echo "==> Downloading ${DMG_NAME}..."
curl -fL --progress-bar "$DMG_URL" -o "$DMG_PATH"

if [[ -n "$CHECKSUMS_URL" ]]; then
  echo "==> Verifying SHA-256 checksum..."
  CHECKSUMS_PATH="${TMP_DIR}/SHA256SUMS.txt"
  curl -fsSL "$CHECKSUMS_URL" -o "$CHECKSUMS_PATH"
  EXPECTED_SHA="$(awk -v file="$DMG_NAME" '$2 == file { print $1; exit }' "$CHECKSUMS_PATH")"
  if [[ -n "$EXPECTED_SHA" ]]; then
    ACTUAL_SHA="$(shasum -a 256 "$DMG_PATH" | awk '{print $1}')"
    if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
      echo "Error: SHA-256 checksum mismatch for ${DMG_NAME}!" >&2
      echo "  expected: ${EXPECTED_SHA}" >&2
      echo "  actual:   ${ACTUAL_SHA}" >&2
      exit 1
    fi
    echo "    SHA-256 verified (${ACTUAL_SHA:0:12}…)."
  else
    echo "    Warning: ${DMG_NAME} not listed in SHA256SUMS.txt; continuing."
  fi
fi

echo "==> Mounting disk image..."
hdiutil attach "$DMG_PATH" -nobrowse -quiet -mountpoint "$MOUNT_DIR"
MOUNTED=1

SRC_APP="${MOUNT_DIR}/${APP_NAME}"
if [[ ! -d "$SRC_APP" ]]; then
  SRC_APP="$(find "$MOUNT_DIR" -maxdepth 2 -name "*.app" -type d | head -n 1 || true)"
fi
if [[ -z "$SRC_APP" || ! -d "$SRC_APP" ]]; then
  echo "Error: could not locate ${APP_NAME} inside the downloaded DMG." >&2
  exit 1
fi

if [[ -n "${BUGLE_INSTALL_DIR:-}" ]]; then
  INSTALL_DIR="$BUGLE_INSTALL_DIR"
  mkdir -p "$INSTALL_DIR"
else
  INSTALL_DIR="/Applications"
  if [[ ! -w "$INSTALL_DIR" ]]; then
    INSTALL_DIR="${HOME}/Applications"
    mkdir -p "$INSTALL_DIR"
  fi
fi
DEST_APP="${INSTALL_DIR}/${APP_NAME}"

# Stop any running instance cleanly before replacing the bundle.
# Match the bundle executable path rather than `pgrep -xq "$running_app"` because the actual
# process binary name inside `Bugle.app` is `bugle-desktop`.
for running_app in "Bugle" "Computer HUD"; do
  app_exec_pattern="${INSTALL_DIR}/${running_app}\\.app/Contents/MacOS/"
  if pgrep -fq "$app_exec_pattern"; then
    echo "==> Closing running ${running_app}..."
    osascript -e "tell application \"${INSTALL_DIR}/${running_app}.app\" to quit" >/dev/null 2>&1 || true
    for _ in 1 2 3 4 5; do
      pgrep -fq "$app_exec_pattern" || break
      sleep 0.5
    done
  fi
done

echo "==> Installing to ${DEST_APP}..."
rm -rf "$DEST_APP"
ditto "$SRC_APP" "$DEST_APP"
detach_dmg

# Only strip quarantine when the bundle is not Developer-ID notarized yet.
if ! spctl --assess --type execute "$DEST_APP" >/dev/null 2>&1; then
  xattr -cr "$DEST_APP" 2>/dev/null || true
fi

echo ""
echo "Installed Bugle to ${DEST_APP}."
echo "Launch it with:"
echo "  open \"${DEST_APP}\""
