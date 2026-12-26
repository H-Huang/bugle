//! Diagnostic probe for Zoom active-speaker detection (AX + Visual green-border OCR).
//!
//! Usage:
//!   # Probe a live Zoom meeting window (AX first, visual border OCR fallback):
//!   cargo run -p perception --example zoom_speaker_probe
//!
//!   # Test the visual green-border + Apple Vision OCR pipeline on any saved Zoom screenshot PNG:
//!   cargo run -p perception --example zoom_speaker_probe -- --image /path/to/zoom_screenshot.png
//!
//!   # Test real ScreenCaptureKit per-window capture + green border + Vision OCR on a mock window
//!   # (for example, a Chrome tab showing a mock Zoom grid with a green border):
//!   cargo run -p perception --example zoom_speaker_probe -- --window "Google Chrome" --title "Mock Zoom"

use perception::ocr::{DefaultOcrEngine, OcrEngine};
use perception::zoom_speaker::{
    detect_zoom_green_speaker_tiles, extract_speaker_from_visual_frame, probe_zoom_active_speaker,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if let Some(pos) = args.iter().position(|a| a == "--image") {
        let path = args.get(pos + 1).expect("expected path after --image");
        let img = image::open(path)
            .expect("failed to open image")
            .to_rgb8();
        let (w, h) = img.dimensions();
        let rgb = img.into_raw();
        let tiles = detect_zoom_green_speaker_tiles(&rgb, w, h);
        println!("Image {path} ({w}x{h}): detected {} green tile(s): {tiles:?}", tiles.len());
        let ocr = DefaultOcrEngine;
        let speaker = extract_speaker_from_visual_frame(&rgb, w, h, false, None, |png| {
            ocr.extract_text(png).ok().flatten()
        });
        println!("Detected active speaker: {speaker:?}");
        return;
    }

    #[cfg(target_os = "macos")]
    if let Some(pos) = args.iter().position(|a| a == "--window") {
        let owner = args.get(pos + 1).expect("expected owner substring after --window");
        let title = args
            .iter()
            .position(|a| a == "--title")
            .and_then(|p| args.get(p + 1))
            .map(String::as_str);
        match perception::zoom_speaker::probe_window_visual_speaker(owner, title, None) {
            Some((win, speaker)) => {
                println!(
                    "Window id={} owner=\"{}\" title=\"{}\" ({}x{}) -> {:?}",
                    win.window_id, win.owner_name, win.title, win.width, win.height, speaker
                );
            }
            None => {
                println!("No active speaker detected in window matching owner=\"{owner}\" title={title:?}");
            }
        }
        return;
    }

    match probe_zoom_active_speaker(None) {
        Some(speaker) => println!("Live Zoom active speaker: {speaker:?}"),
        None => println!("No active Zoom meeting speaker detected right now."),
    }
}
