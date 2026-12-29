# Ghost Cursor (Standalone Experiment)

A self-contained macOS native Swift prototype for **visual agent monitoring** — completely isolated from Computer HUD's Rust/Tauri workspace so we can test whether it's genuinely helpful before deciding whether to integrate or discard it.

## What It Tests
- **Native `NSPanel` + `CALayer` Ghost Cursor (~2–3 MB RAM):** Smooth Core Animation cursor glide, click ripple, floating action pill, target bounding-box highlight, and subtle pulsing target-window perimeter glow (inspired by OpenAI Codex Computer Use & Anthropic Claude).
- **Zero Screenshot / VLM Pollution:** Every overlay panel sets `sharingType = .none` (`NSWindowSharingNone`) and `ignoresMouseEvents = true` + `.nonactivatingPanel`, so it never steals focus and never shows up in ScreenCaptureKit captures or screen shares.
- **True Background Clicking (`AXUIElementPerformAction` / `kAXPressAction`):** Enables `AXManualAccessibility` & `AXEnhancedUserInterface` on Electron/Chromium apps (Orca, Chrome, VS Code, Slack) and presses buttons without moving your physical mouse pointer.
- **Anti-Leak Cleanup + Instant Human Takeover:** Strict TTL auto-dismiss timer + `SIGINT`/`SIGTERM` cleanup (no orphaned cursors), plus a 380 ms pre-click anticipation beat that immediately aborts if you press **`Esc`**, click, or move your mouse > 42 pt.

## Quickstart

```bash
cd experiments/ghost-cursor
swift build
```

### 1. List matching windows or interactive AX controls (read-only)
```bash
# List all windows for an app (shows stable CGWindowID, PID, title, frame, and display):
.build/debug/ghost-cursor windows --app "Google Chrome"

# List controls in an app (prints a sibling window header when >1 window matches):
.build/debug/ghost-cursor list --app Orca

# Target a specific window by CGWindowID, title substring, index, or inspect all windows:
.build/debug/ghost-cursor list --app "Google Chrome" --window-id 4910
.build/debug/ghost-cursor list --app "Google Chrome" --window "Bugle"
.build/debug/ghost-cursor list --app "Google Chrome" --all-windows
```

### 2. Visual non-clicking tour (safest way to feel the overlay)
```bash
.build/debug/ghost-cursor demo --app Orca
```

### 3. Highlight a specific control without clicking
```bash
.build/debug/ghost-cursor preview "Toggle sidebar" --app Orca --seconds 4
```

### 4. Test a live background `AXPress` click (your real mouse won't move!)
```bash
# Dry-run first (safe):
.build/debug/ghost-cursor click "Toggle sidebar" --app Orca

# Live background AXPress (press Esc or wiggle mouse during the 380ms beat to abort):
.build/debug/ghost-cursor click "Toggle sidebar" --app Orca --live
```

### 5. Drive the overlay from any external agent via NDJSON stdin (`watch`)
```bash
printf '%s\n' \
  '{"cmd":"move","x":600,"y":300,"label":"Inspecting toolbar","tone":"sky"}' \
  '{"cmd":"pulse","x":600,"y":300,"tone":"emerald"}' | .build/debug/ghost-cursor watch
```

## Run Built-In Self-Tests (No Xcode Needed)
```bash
cd experiments/ghost-cursor && .build/debug/ghost-cursor selftest
```
