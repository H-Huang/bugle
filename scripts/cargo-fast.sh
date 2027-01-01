#!/usr/bin/env bash
# Fast, lock-aware Cargo test & lint runner for Bugle.
#
# Eliminates the two biggest inner-loop bottlenecks:
#   1. Lock contention on `target-check/debug/.cargo-lock` across concurrent agents / `pnpm dev`:
#      - Zero-heavy-dep pure-Rust crates (`dictation-core`, `shared-types`, `hud-sdk`) run in a
#        tiny dedicated `target-core` (~45-150 MB) so they NEVER block behind desktop builds.
#      - Desktop / workspace commands probe `target-check` first and automatically fall back to
#        `target` if `target-check` is locked while `target` is idle (0 extra disk space!).
#   2. Heavy 54 MB static linking on desktop tests:
#      - `desktop` / `desktop-clippy` / `desktop-check` use `--features dev-dylib` (~7.1 MB test
#        binary linked against prebuilt `libhud_dev_dylib.dylib`, sharing `pnpm dev`'s cache).
#
# Usage:
#   ./scripts/cargo-fast.sh core [cargo-test-args...]          # dictation-core in target-core
#   ./scripts/cargo-fast.sh dictation [cargo-test-args...]     # dictation-core + desktop-core in target-core (~1s)
#   ./scripts/cargo-fast.sh light [cargo-test-args...]         # dictation-core + call-core + desktop-core + shared-types + hud-sdk in target-core
#   ./scripts/cargo-fast.sh desktop [cargo-test-args...]       # bugle-desktop --features dev-dylib --lib
#   ./scripts/cargo-fast.sh desktop-ci [cargo-test-args...]    # desktop tests with empty BUGLE_MODELS_DIR (matches clean CI)
#   ./scripts/cargo-fast.sh desktop-clippy [args...]           # clippy -p bugle-desktop --features dev-dylib --lib
#   ./scripts/cargo-fast.sh desktop-check [args...]            # check -p bugle-desktop --features dev-dylib --lib --tests
#   ./scripts/cargo-fast.sh prune [prune-target args...]       # lock-safe hash-based target cleanup
#   ./scripts/cargo-fast.sh <any-cargo-args...>                # pass-through with automatic unlocked target dir

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Prevent macOS Spotlight (`mds`/`fseventsd`) from indexing high-churn Cargo build outputs.
ensure_no_spotlight_index() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    local dir="$1"
    mkdir -p "$dir" 2>/dev/null || true
    [[ -f "$dir/.metadata_never_index" ]] || touch "$dir/.metadata_never_index" 2>/dev/null || true
  fi
}

pick_heavy_target_dir() {
  if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
    printf '%s\n' "$CARGO_TARGET_DIR"
    return 0
  fi
  # Single Python probe across all 3 Cargo lockfiles (`.cargo-lock`, `.cargo-build-lock`,
  # `.cargo-artifact-lock`): prefers `target-check` so `pnpm dev` keeps primary ownership
  # of `target/`, falling back to `target` if `target-check` is busy while `target` is idle.
  python3 - <<'PY'
import fcntl, os

LOCKS = (".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock")

def is_unlocked(base):
    for name in LOCKS:
        p = os.path.join(base, "debug", name)
        if not os.path.exists(p):
            continue
        try:
            fd = os.open(p, os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            return False
        finally:
            os.close(fd)
    return True

if is_unlocked("target-check"):
    print("target-check")
elif os.path.isdir(os.path.join("target", "debug")) and is_unlocked("target"):
    print("target")
else:
    print("target-check")
PY
}

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 {core|light|desktop|desktop-ci|desktop-clippy|desktop-check|prune|<cargo args...>}" >&2
  exit 2
fi

cmd="$1"
shift

case "$cmd" in
  core)
    target_dir="${CARGO_TARGET_DIR:-target-core}"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo t-core "$@"
    ;;
  dictation)
    target_dir="${CARGO_TARGET_DIR:-target-core}"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo test -p dictation-core -p desktop-core --lib "$@"
    ;;
  light)
    target_dir="${CARGO_TARGET_DIR:-target-core}"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo test -p dictation-core -p call-core -p desktop-core -p hardware-tier -p shared-types -p hud-sdk --lib "$@"
    ;;
  desktop)
    target_dir="$(pick_heavy_target_dir)"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo t-fast "$@"
    ;;
  desktop-ci)
    target_dir="$(pick_heavy_target_dir)"
    ensure_no_spotlight_index "$target_dir"
    clean_models_dir="$(mktemp -d "${TMPDIR:-/tmp}/bugle-ci-models.XXXXXX")"
    trap 'rm -rf "$clean_models_dir"' EXIT
    CARGO_TARGET_DIR="$target_dir" BUGLE_MODELS_DIR="$clean_models_dir" cargo t-fast "$@"
    ;;
  desktop-clippy)
    target_dir="$(pick_heavy_target_dir)"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo cl-fast "$@"
    ;;
  desktop-check)
    target_dir="$(pick_heavy_target_dir)"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo chk-fast "$@"
    ;;
  prune)
    exec "$ROOT_DIR/scripts/prune-target.sh" "$@"
    ;;
  *)
    target_dir="$(pick_heavy_target_dir)"
    ensure_no_spotlight_index "$target_dir"
    exec env CARGO_TARGET_DIR="$target_dir" cargo "$cmd" "$@"
    ;;
esac
