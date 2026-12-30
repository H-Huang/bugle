#!/usr/bin/env bash
# Lock-safe, hash-aware Cargo target pruner for Bugle.
#
# Why workspace/incremental-focused hash pruning instead of `find -mtime +0 -delete`?
#   - Naive `mtime > 24h` deletion wipes warm, still-active third-party `.rlib`s
#     (whisper-rs-sys, llama-cpp-sys-2, ort, objc2) overnight, causing full rebuilds the next day.
#   - Aggressive third-party hash pruning can also evict a still-active `dev-dylib` hash
#     whose mtime is older than recent static/clippy hashes.
#   - By default, this script prunes:
#       1. `debug/incremental/` (only used by workspace crates; keeping newest 3 hashes
#          per crate & newest 2 sessions per hash reclaims 20-35 GB with ZERO third-party rebuilds).
#       2. `debug/deps/` workspace crate artifacts, test/bin executables (`ext == ""`),
#          and orphaned `*.rcgu.o` files (>30 min).
#       3. Truly dead third-party `deps/` and `build/` entries older than `--third-party-days`
#          (default: 7 days, always keeping at least the newest 3 hashes per artifact).
#       4. Old `cargo-timings/cargo-timing-*.html` reports (keeping newest 5).
#
# Usage:
#   ./scripts/prune-target.sh [--dry-run] [--quiet] [--aggressive] [target dirs...]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

exec python3 - "$@" <<'PY'
import argparse
import fcntl
import os
import re
import shutil
import time
from collections import defaultdict

HASH_RE = re.compile(r"^(.+)-([0-9a-f]{16})(\..+)?$")
INC_RE = re.compile(r"^(.+)-([0-9a-z]{10,16})$")
LOCK_NAMES = (".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock")

# Workspace crate stems (both `foo` and `libfoo` in debug/deps).
WORKSPACE_STEMS = {
    "shared_types",
    "hud_sdk",
    "dictation_core",
    "call_core",
    "desktop_core",
    "embedded_llm",
    "hud_llm_worker",
    "bugle_llm",
    "perception",
    "adapters",
    "context_engine",
    "agent_bus",
    "bugle_mcp",
    "hud_devtools",
    "hud_mcp_installer",
    "hud_dev_dylib",
    "bugle_desktop",
    "bugle_desktop_lib",
    "computer_hud_desktop",
    "computer_hud_desktop_lib",
    "live_dictation_e2e",
    "record_mode_e2e",
    "ipc_contract",
    "linux_runtime_e2e",
    "mcp_stdio_e2e",
    "mcp_stdio_and_providers_e2e",
    "voice_submit_pipeline_e2e",
    "voice_submit_real_audio_e2e",
}


def is_workspace_prefix(prefix: str) -> bool:
    stem = prefix[3:] if prefix.startswith("lib") else prefix
    return stem in WORKSPACE_STEMS


def is_unlocked(target_dir: str) -> bool:
    for sub in ("debug", "release"):
        for name in LOCK_NAMES:
            p = os.path.join(target_dir, sub, name)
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


def dir_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def newest_mtime(path: str) -> float:
    newest = 0.0
    try:
        newest = os.path.getmtime(path)
    except OSError:
        return 0.0
    try:
        for entry in os.scandir(path):
            try:
                mt = entry.stat(follow_symlinks=False).st_mtime
                if mt > newest:
                    newest = mt
            except OSError:
                pass
    except OSError:
        pass
    return newest


def prune_target(
    base: str,
    keep_inc_hashes: int,
    keep_ws_hashes: int,
    keep_bins: int,
    min_age_secs: int,
    third_party_max_age_secs: int,
    aggressive: bool,
    dry_run: bool,
):
    dbg = os.path.join(base, "debug")
    if not os.path.isdir(dbg):
        return None
    if not is_unlocked(base):
        return {"skipped": True}

    now = time.time()
    recent_cutoff = now - min_age_secs
    third_party_cutoff = now - third_party_max_age_secs
    files_removed = 0
    dirs_removed = 0
    bytes_reclaimed = 0

    # 1. Prune debug/incremental: keep newest `keep_inc_hashes` crate hashes and newest 2 sessions each.
    inc_dir = os.path.join(dbg, "incremental")
    if os.path.isdir(inc_dir):
        groups = defaultdict(list)
        for name in os.listdir(inc_dir):
            p = os.path.join(inc_dir, name)
            if not os.path.isdir(p):
                continue
            m = INC_RE.match(name)
            if not m:
                continue
            groups[m.group(1)].append((newest_mtime(p), p))

        for items in groups.values():
            items.sort(reverse=True)
            for mt, p in items[keep_inc_hashes:]:
                if mt >= recent_cutoff:
                    continue
                bytes_reclaimed += dir_size(p)
                dirs_removed += 1
                if not dry_run:
                    shutil.rmtree(p, ignore_errors=True)
            for _, p in items[:keep_inc_hashes]:
                try:
                    sessions = []
                    for sname in os.listdir(p):
                        sp = os.path.join(p, sname)
                        if os.path.isdir(sp):
                            sessions.append((newest_mtime(sp), sp))
                    sessions.sort(reverse=True)
                    for smt, sp in sessions[2:]:
                        if smt >= recent_cutoff:
                            continue
                        bytes_reclaimed += dir_size(sp)
                        dirs_removed += 1
                        if not dry_run:
                            shutil.rmtree(sp, ignore_errors=True)
                except OSError:
                    pass

    # 2. Prune debug/deps:
    #    - Always remove orphaned *.rcgu.o (> min_age_secs).
    #    - For executables/test binaries (`ext == ""`) and workspace crates, keep newest N hashes.
    #    - For third-party `.rlib`/`.rmeta`/`.d`/`.dylib`, never evict active hashes: only prune
    #      entries beyond the newest 4 hashes that are also older than `third_party_cutoff`
    #      (or `recent_cutoff` under `--aggressive`).
    deps_dir = os.path.join(dbg, "deps")
    if os.path.isdir(deps_dir):
        groups = defaultdict(list)
        for name in os.listdir(deps_dir):
            p = os.path.join(deps_dir, name)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not os.path.isfile(p) or os.path.islink(p):
                continue
            if name.endswith(".rcgu.o") and st.st_mtime < recent_cutoff:
                bytes_reclaimed += st.st_size
                files_removed += 1
                if not dry_run:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
                continue
            m = HASH_RE.match(name)
            if not m:
                continue
            prefix, _, ext = m.group(1), m.group(2), m.group(3) or ""
            groups[(prefix, ext)].append((st.st_mtime, st.st_size, p))

        for (prefix, ext), items in groups.items():
            items.sort(reverse=True)
            if ext == "":
                limit = keep_bins
                cutoff = recent_cutoff
            elif is_workspace_prefix(prefix):
                limit = keep_ws_hashes
                cutoff = recent_cutoff
            else:
                limit = 4
                cutoff = recent_cutoff if aggressive else third_party_cutoff

            for mt, sz, p in items[limit:]:
                if mt >= cutoff:
                    continue
                bytes_reclaimed += sz
                files_removed += 1
                if not dry_run:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    # 3. Prune debug/build: only prune truly old superseded build dirs (> third_party_cutoff,
    #    or > recent_cutoff with --aggressive), keeping newest 3 of each (crate, has_out) kind.
    bld_dir = os.path.join(dbg, "build")
    if os.path.isdir(bld_dir):
        groups = defaultdict(list)
        for name in os.listdir(bld_dir):
            p = os.path.join(bld_dir, name)
            if not os.path.isdir(p):
                continue
            m = HASH_RE.match(name)
            if not m:
                continue
            has_out = os.path.isdir(os.path.join(p, "out"))
            groups[(m.group(1), has_out)].append((newest_mtime(p), p))

        cutoff = recent_cutoff if aggressive else third_party_cutoff
        for items in groups.values():
            items.sort(reverse=True)
            for mt, p in items[3:]:
                if mt >= cutoff:
                    continue
                bytes_reclaimed += dir_size(p)
                dirs_removed += 1
                if not dry_run:
                    shutil.rmtree(p, ignore_errors=True)

    # 4. Prune old cargo-timings HTML reports (keep newest 5 + cargo-timing.html).
    timings_dir = os.path.join(base, "cargo-timings")
    if os.path.isdir(timings_dir):
        reports = []
        for name in os.listdir(timings_dir):
            if name.startswith("cargo-timing-") and name.endswith(".html"):
                p = os.path.join(timings_dir, name)
                try:
                    st = os.stat(p)
                    reports.append((st.st_mtime, st.st_size, p))
                except OSError:
                    pass
        reports.sort(reverse=True)
        for _, sz, p in reports[5:]:
            bytes_reclaimed += sz
            files_removed += 1
            if not dry_run:
                try:
                    os.unlink(p)
                except OSError:
                    pass

    return {
        "skipped": False,
        "files": files_removed,
        "dirs": dirs_removed,
        "bytes": bytes_reclaimed,
    }


def main():
    ap = argparse.ArgumentParser(description="Lock-safe hash-aware Cargo target pruner.")
    ap.add_argument("--dry-run", action="store_true", help="Report savings without deleting.")
    ap.add_argument("--quiet", action="store_true", help="Only print if space was reclaimed.")
    ap.add_argument("--aggressive", action="store_true", help="Also prune superseded third-party deps/build hashes (>min-age-mins).")
    ap.add_argument("--keep-inc-hashes", type=int, default=3, help="Incremental hashes to keep per crate (default: 3).")
    ap.add_argument("--keep-ws-hashes", type=int, default=3, help="Deps hashes to keep per workspace crate artifact (default: 3).")
    ap.add_argument("--keep-bins", type=int, default=2, help="Hashes to keep per executable/test binary (default: 2).")
    ap.add_argument("--min-age-mins", type=int, default=30, help="Never delete artifacts newer than N minutes (default: 30).")
    ap.add_argument("--third-party-days", type=int, default=7, help="Only prune superseded third-party deps/build hashes older than N days (default: 7).")
    ap.add_argument("dirs", nargs="*", help="Target directories to prune (default: target target-check target-core).")
    args = ap.parse_args()

    targets = args.dirs or ["target", "target-check", "target-core"]
    total_bytes = 0
    total_files = 0
    total_dirs = 0

    for d in targets:
        if not os.path.isdir(d):
            continue
        res = prune_target(
            d,
            keep_inc_hashes=max(1, args.keep_inc_hashes),
            keep_ws_hashes=max(1, args.keep_ws_hashes),
            keep_bins=max(1, args.keep_bins),
            min_age_secs=max(0, args.min_age_mins) * 60,
            third_party_max_age_secs=max(1, args.third_party_days) * 86400,
            aggressive=args.aggressive,
            dry_run=args.dry_run,
        )
        if res is None:
            continue
        if res["skipped"]:
            if not args.quiet:
                print(f"[prune-target] {d}: skipped (Cargo lock active)")
            continue
        total_bytes += res["bytes"]
        total_files += res["files"]
        total_dirs += res["dirs"]
        if not args.quiet or res["bytes"] > 0:
            verb = "would reclaim" if args.dry_run else "reclaimed"
            print(
                f"[prune-target] {d}: {verb} {res['bytes'] / 1e9:.2f} GB "
                f"({res['files']} files, {res['dirs']} dirs)"
            )

    if not args.quiet and len(targets) > 1:
        verb = "Would reclaim" if args.dry_run else "Reclaimed"
        print(
            f"[prune-target] Total: {verb} {total_bytes / 1e9:.2f} GB "
            f"({total_files} files, {total_dirs} dirs)"
        )


if __name__ == "__main__":
    main()
PY
