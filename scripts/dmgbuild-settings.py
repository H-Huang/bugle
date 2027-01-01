# dmgbuild settings for Bugle's macOS disk image.
# Writes a deterministic Finder .DS_Store (without requiring Finder/AppleScript GUI
# permissions), so headless GitHub Actions CI and local builds produce the exact
# same 660x400 Retina drag-to-Applications layout.
#
# Invoked by scripts/build-macos-dmg.sh with `-D app=... -D background=... -D icon=...`.

import os

app_path = defines.get("app", "target/release/bundle/macos/Bugle.app")
app_name = os.path.basename(app_path.rstrip("/"))
background_path = defines.get(
    "background",
    "apps/desktop/src-tauri/icons/dmg-background.png",
)
icon_path = defines.get(
    "icon",
    "apps/desktop/src-tauri/icons/icon.icns",
)

# Output image format: compressed zlib UDZO (standard macOS distribution DMG).
format = "UDZO"
compression_level = 9
size = None

# Volume contents: Bugle.app on the left, Applications symlink on the right.
files = [app_path]
symlinks = {"Applications": "/Applications"}

# Custom mounted-volume icon (.VolumeIcon.icns, hidden from Finder view).
if icon_path and os.path.exists(icon_path):
    icon = icon_path

# HiDPI multi-rep TIFF (built via `tiffutil -cathidpicheck` from 1x + 2x PNGs)
# or 1x PNG fallback. Stored in hidden `.background/` on the volume.
background = background_path

# Finder window chrome & bounds: 660x400 content area matching dmg-background.png.
show_status_bar = False
show_tab_view = False
show_toolbar = False
show_pathbar = False
show_sidebar = False
sidebar_width = 180

# ((x, y), (width, height)) of the Finder window frame. Finder's `bwsp`
# WindowBounds includes the ~28pt title bar, so height=428 yields an exact
# 660x400 content viewport with zero vertical scrolling or cropping.
window_rect = ((200, 140), (660, 428))

default_view = "icon-view"
show_icon_preview = False
include_icon_view_settings = "auto"
include_list_view_settings = "auto"

arrange_by = None
grid_offset = (0, 0)
grid_spacing = 100
scroll_position = (0, 0)
label_pos = "bottom"
text_size = 13
icon_size = 112

# Exact icon centers aligned with scripts/generate-dmg-background.swift:
#   Bugle.app    -> (180, 185)  left halo
#   Applications -> (480, 185)  right dashed drop zone
icon_locations = {
    app_name: (180, 185),
    "Applications": (480, 185),
}
