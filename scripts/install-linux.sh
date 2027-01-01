#!/usr/bin/env bash
# One-line Linux installer for Bugle.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-linux.sh | bash
#   ./scripts/install-linux.sh                 # install latest stable release (auto .deb or .AppImage)
#   ./scripts/install-linux.sh --appimage      # force AppImage install (~/.local/bin/bugle)
#   ./scripts/install-linux.sh --deb           # force Debian/Ubuntu .deb install (requires sudo/root)
#   ./scripts/install-linux.sh --beta          # install latest beta/RC prerelease
#   ./scripts/install-linux.sh --nightly       # install latest nightly prerelease
#   ./scripts/install-linux.sh v0.2.0          # install a specific release tag

set -euo pipefail

REPO="${BUGLE_REPO:-${COMPUTER_HUD_REPO:-H-Huang/bugle}}"
API_BASE="${BUGLE_API_BASE:-https://api.github.com}"
DOWNLOAD_BASE="${BUGLE_DOWNLOAD_BASE:-https://github.com}"
VERSION="latest"
FORMAT="${BUGLE_LINUX_FORMAT:-auto}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --appimage)
      FORMAT="appimage"
      shift
      ;;
    --deb)
      FORMAT="deb"
      shift
      ;;
    --beta|beta|--nightly|nightly)
      VERSION="$1"
      shift
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      VERSION="$1"
      shift
      ;;
  esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Error: this installer is for Linux only." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ;;
  *)
    echo "Error: unsupported Linux architecture: ${ARCH} (x86_64/amd64 required)." >&2
    exit 1
    ;;
esac

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl is required to download Bugle." >&2
  exit 1
fi

can_use_apt() {
  command -v apt-get >/dev/null 2>&1 && command -v dpkg >/dev/null 2>&1
}

has_controlling_tty() {
  ( : </dev/tty ) 2>/dev/null
}

can_elevate() {
  [[ "$(id -u)" -eq 0 ]] && return 0
  command -v sudo >/dev/null 2>&1 || return 1
  sudo -n true 2>/dev/null && return 0
  has_controlling_tty && return 0
  return 1
}

if [[ "$FORMAT" == "auto" ]]; then
  if can_use_apt && can_elevate; then
    FORMAT="deb"
  else
    FORMAT="appimage"
  fi
fi

case "$FORMAT" in
  deb)
    ASSET_SUFFIX="_amd64.deb"
    ;;
  appimage)
    ASSET_SUFFIX="_amd64.AppImage"
    ;;
  *)
    echo "Error: unsupported format '${FORMAT}' (expected auto, deb, or appimage)." >&2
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

echo "==> Looking up Bugle release (${VERSION}, linux ${ARCH}, ${FORMAT})..."
RELEASE_JSON="$(curl -fsSL -H "Accept: application/vnd.github+json" "$API_URL" 2>/dev/null || true)"
if [[ -z "$RELEASE_JSON" ]]; then
  echo "Error: could not fetch release metadata from ${API_URL}." >&2
  echo "Check that a public GitHub Release exists for '${VERSION}', or build from source with 'pnpm build'." >&2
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

ASSET_URL="$(extract_download_url "$ASSET_SUFFIX")"
if [[ -z "$ASSET_URL" ]]; then
  echo "Error: no Linux installer matching '*${ASSET_SUFFIX}' was found in release '${VERSION}'." >&2
  exit 1
fi
CHECKSUMS_URL="$(extract_download_url "SHA256SUMS.txt")"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bugle-install.XXXXXX")"
chmod 755 "$TMP_DIR"
ASSET_NAME="$(basename "$ASSET_URL")"
ASSET_PATH="${TMP_DIR}/${ASSET_NAME}"

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "==> Downloading ${ASSET_NAME}..."
curl -fL --progress-bar "$ASSET_URL" -o "$ASSET_PATH"

if [[ -n "$CHECKSUMS_URL" ]]; then
  echo "==> Verifying SHA-256 checksum..."
  CHECKSUMS_PATH="${TMP_DIR}/SHA256SUMS.txt"
  curl -fsSL "$CHECKSUMS_URL" -o "$CHECKSUMS_PATH"
  EXPECTED_SHA="$(awk -v file="$ASSET_NAME" '$2 == file { print $1; exit }' "$CHECKSUMS_PATH")"
  if [[ -n "$EXPECTED_SHA" ]]; then
    if command -v sha256sum >/dev/null 2>&1; then
      ACTUAL_SHA="$(sha256sum "$ASSET_PATH" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
      ACTUAL_SHA="$(shasum -a 256 "$ASSET_PATH" | awk '{print $1}')"
    else
      ACTUAL_SHA=""
    fi
    if [[ -n "$ACTUAL_SHA" && "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
      echo "Error: SHA-256 checksum mismatch for ${ASSET_NAME}!" >&2
      echo "  expected: ${EXPECTED_SHA}" >&2
      echo "  actual:   ${ACTUAL_SHA}" >&2
      exit 1
    fi
    if [[ -n "$ACTUAL_SHA" ]]; then
      echo "    SHA-256 verified (${ACTUAL_SHA:0:12}…)."
    fi
  else
    echo "    Warning: ${ASSET_NAME} not listed in SHA256SUMS.txt; continuing."
  fi
fi

if [[ "$FORMAT" == "deb" ]]; then
  echo "==> Installing Debian package (${ASSET_NAME})..."
  if [[ "$(id -u)" -eq 0 ]]; then
    apt-get install -y "$ASSET_PATH"
  elif sudo -n true 2>/dev/null; then
    sudo -n apt-get install -y "$ASSET_PATH"
  elif has_controlling_tty; then
    sudo apt-get install -y "$ASSET_PATH" </dev/tty
  else
    echo "Error: root or sudo access is required to install the .deb package (re-run with --appimage for a user-local install)." >&2
    exit 1
  fi
  echo ""
  echo "Installed Bugle via Debian package."
  echo "Launch it from your application menu or run:"
  echo "  bugle-desktop"
else
  BIN_DIR="${HOME}/.local/bin"
  DEST_BIN="${BIN_DIR}/bugle"
  APPS_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
  DESKTOP_FILE="${APPS_DIR}/bugle.desktop"

  mkdir -p "$BIN_DIR" "$APPS_DIR"
  echo "==> Installing AppImage to ${DEST_BIN}..."
  install -m 755 "$ASSET_PATH" "$DEST_BIN"

  cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Bugle
Comment=Local-first floating desktop HUD for voice typing, rolling memory, and coding agents
Exec=${DEST_BIN}
Terminal=false
Categories=Utility;Development;
StartupNotify=true
EOF

  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
  fi

  echo ""
  echo "Installed Bugle AppImage to ${DEST_BIN}."
  case ":${PATH}:" in
    *":${BIN_DIR}:"*)
      echo "Launch it from your application menu or run:"
      echo "  bugle"
      ;;
    *)
      echo "Launch it from your application menu or run:"
      echo "  \"${DEST_BIN}\""
      echo "(Tip: add ${BIN_DIR} to your PATH to run 'bugle' directly.)"
      ;;
  esac
fi
