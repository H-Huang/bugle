#!/usr/bin/env bash
# Fast, repeatable Ubuntu 24.04 Linux Clippy + Unit + Xvfb/D-Bus Integration test runner.
#
# Usage:
#   ./scripts/test-linux-docker.sh              # Full workspace Clippy + Tests under Xvfb + D-Bus
#   ./scripts/test-linux-docker.sh fast         # Fast inner loop (perception, embedded-llm, shared-types, dictation-core)
#   ./scripts/test-linux-docker.sh e2e          # Linux X11/D-Bus/AT-SPI2 runtime integration tests only
#   ./scripts/test-linux-docker.sh shell        # Interactive bash shell inside the Linux test container
#   ./scripts/test-linux-docker.sh --rebuild    # Force rebuild of the cached Docker image first

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="computer-hud-linux-test:ubuntu24.04"
DOCKERFILE="${REPO_ROOT}/docker/linux-test.Dockerfile"
CARGO_VOL="hud-linux-cargo"
TARGET_VOL="hud-linux-target"

REBUILD=0
MODE="full"

for arg in "$@"; do
  case "$arg" in
    --rebuild)
      REBUILD=1
      ;;
    fast|full|e2e|shell)
      MODE="$arg"
      ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (expected: fast | full | e2e | shell | --rebuild)" >&2
      exit 2
      ;;
  esac
done

if ! docker info >/dev/null 2>&1; then
  echo "Error: Docker daemon is not running. Start Docker Desktop / Colima / OrbStack and retry." >&2
  exit 1
fi

# Build the cached Ubuntu 24.04 image once (subsequent runs start in <1s).
if [[ "$REBUILD" -eq 1 ]] || ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  echo "==> Building cached Linux test image (${IMAGE_NAME})..."
  docker build -t "$IMAGE_NAME" -f "$DOCKERFILE" "$REPO_ROOT"
fi

COMMON_ARGS=(
  --rm
  -v "${REPO_ROOT}:/work:ro"
  -v "${CARGO_VOL}:/cargo-cache"
  -v "${TARGET_VOL}:/target-linux"
  -w /work
  -e CARGO_HOME=/cargo-cache
  -e CARGO_TARGET_DIR=/target-linux
  -e XDG_CACHE_HOME=/cargo-cache/xdg-cache
  -e RUST_BACKTRACE=1
)

# Use `lld` inside the container (5x faster & much lower peak RAM than GNU `ld` in small Docker VMs).
# Auto-scale Cargo build jobs to up to 4 cores (overridable via LINUX_DOCKER_JOBS) while avoiding OOM in tiny VMs.
# Keep `+fp16` on aarch64 Linux for `candle-core -> gemm-f16`.
DOCKER_RUSTFLAGS_SETUP='
  if [[ -n "'"${LINUX_DOCKER_JOBS:-}"'" ]]; then
    export CARGO_BUILD_JOBS="'"${LINUX_DOCKER_JOBS:-}"'"
  else
    _cores="$(nproc 2>/dev/null || echo 2)"
    export CARGO_BUILD_JOBS="$(( _cores > 4 ? 4 : _cores ))"
  fi
  if [[ "$(uname -m)" == "aarch64" ]]; then
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=clang
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=lld -C target-feature=+fp16"
  else
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=lld"
  fi
'

# Helper that runs a command under headless Xvfb (with MIT-SCREEN-SAVER) + a fresh D-Bus session.
XVFB_DBUS_PREFIX='xvfb-run -a -s "-screen 0 1280x800x24" dbus-run-session --'

case "$MODE" in
  shell)
    exec docker run -it "${COMMON_ARGS[@]}" "$IMAGE_NAME" bash
    ;;
  fast)
    echo "==> Running fast Linux Clippy + unit + runtime E2E tests in Docker..."
    exec docker run "${COMMON_ARGS[@]}" "$IMAGE_NAME" bash -lc "
      set -euo pipefail
      ${DOCKER_RUSTFLAGS_SETUP}
      cargo clippy -p shared-types -p dictation-core -p embedded-llm -p perception --all-targets -- -D warnings
      ${XVFB_DBUS_PREFIX} cargo test -p shared-types -p dictation-core -p embedded-llm -p perception --lib --tests
    "
    ;;
  e2e)
    echo "==> Running Linux X11/D-Bus/AT-SPI2 runtime integration tests in Docker..."
    exec docker run "${COMMON_ARGS[@]}" "$IMAGE_NAME" bash -lc "
      set -euo pipefail
      ${DOCKER_RUSTFLAGS_SETUP}
      ${XVFB_DBUS_PREFIX} cargo test -p perception --test linux_runtime_e2e -- --nocapture
    "
    ;;
  full)
    echo "==> Running full Linux workspace Clippy + tests under Xvfb + D-Bus in Docker..."
    exec docker run "${COMMON_ARGS[@]}" "$IMAGE_NAME" bash -lc "
      set -euo pipefail
      ${DOCKER_RUSTFLAGS_SETUP}
      cargo cl-all
      ${XVFB_DBUS_PREFIX} cargo t
    "
    ;;
esac
