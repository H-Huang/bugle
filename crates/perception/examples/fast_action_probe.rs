//! CLI validation probe for single-step fast visual clicking (AX tree -> Apple Vision OCR).
//!
//! Examples:
//!   cargo run -p perception --example fast_action_probe -- --target "Settings" --dry-run
//!   cargo run -p perception --example fast_action_probe -- --image /path/to/screen.png --target "Submit"
//!   cargo run -p perception --example fast_action_probe -- --target "Mute" --execute

use perception::{
    execute_click_at, inspect_focused_window_basic, match_ocr_boxes, ocr_boxes_from_image_bytes,
    resolve_visual_target_local, MouseButtonKind, ScreenRect,
};
use std::env;
use std::fs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut target: Option<String> = None;
    let mut image_path: Option<String> = None;
    let mut execute = false;
    let mut list_only = false;
    let mut pid_override: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" | "-t" => {
                if let Some(v) = args.get(i + 1) {
                    target = Some(v.clone());
                    i += 1;
                }
            }
            "--image" | "-i" => {
                if let Some(v) = args.get(i + 1) {
                    image_path = Some(v.clone());
                    i += 1;
                }
            }
            "--execute" => execute = true,
            "--dry-run" => execute = false,
            "--list" => list_only = true,
            "--pid" => {
                if let Some(v) = args.get(i + 1) {
                    pid_override = v.parse::<u32>().ok();
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(path) = image_path {
        let bytes = fs::read(&path).expect("failed to read image file");
        let img = image::load_from_memory(&bytes).expect("failed to decode image");
        let display = ScreenRect {
            x: 0.0,
            y: 0.0,
            width: img.width() as f64,
            height: img.height() as f64,
        };
        let t0 = Instant::now();
        let boxes = ocr_boxes_from_image_bytes(&bytes);
        let ocr_ms = t0.elapsed().as_millis();
        println!("Vision OCR found {} text boxes in {} ms", boxes.len(), ocr_ms);
        if list_only || target.is_none() {
            for b in boxes.iter().take(40) {
                println!(
                    "  [{:.2}] {:?} @ ({:.0}, {:.0}, {:.0}x{:.0})",
                    b.confidence,
                    b.text,
                    b.x * display.width,
                    b.y * display.height,
                    b.w * display.width,
                    b.h * display.height,
                );
            }
            return;
        }
        let query = target.unwrap();
        let hits = match_ocr_boxes(&query, &boxes, display, None);
        if hits.is_empty() {
            println!("No OCR match for {:?}", query);
        } else {
            for (idx, h) in hits.iter().take(5).enumerate() {
                println!(
                    "  #{} [{:?}] conf={:.2} label={:?} center=({:.1}, {:.1}) bounds=({:.0},{:.0},{:.0}x{:.0})",
                    idx + 1,
                    h.tier,
                    h.confidence,
                    h.label,
                    h.center_x,
                    h.center_y,
                    h.bounds.x,
                    h.bounds.y,
                    h.bounds.width,
                    h.bounds.height,
                );
            }
        }
        return;
    }

    let win = inspect_focused_window_basic();
    let pid = pid_override.or(win.pid);
    let bounds = if win.width > 0 && win.height > 0 {
        Some(ScreenRect {
            x: f64::from(win.x),
            y: f64::from(win.y),
            width: f64::from(win.width),
            height: f64::from(win.height),
        })
    } else {
        None
    };
    println!(
        "Focused window: app={:?} title={:?} pid={:?} bounds=({}, {}, {}x{})",
        win.app_name, win.window_title, win.pid, win.x, win.y, win.width, win.height
    );

    if list_only {
        if let Some(p) = pid {
            let els = perception::list_ax_interactive_elements(p, 450);
            println!("AX interactive elements ({}):", els.len());
            for el in els.iter().take(40) {
                println!(
                    "  [{}] {:?} @ ({:.0}, {:.0}, {:.0}x{:.0}) enabled={}",
                    el.role,
                    el.primary_label(),
                    el.x,
                    el.y,
                    el.w,
                    el.h,
                    el.enabled
                );
            }
        }
        return;
    }

    let query = target.expect("pass --target \"<label>\" or --list");
    let res = resolve_visual_target_local(&query, pid, bounds, false);
    println!(
        "Resolved in {} ms (ax_elements={}, ocr_boxes={})",
        res.elapsed_ms, res.ax_element_count, res.ocr_box_count
    );
    match res.best {
        Some(hit) => {
            println!(
                "BEST: [{}] conf={:.2} label={:?} role={:?} center=({:.1}, {:.1})",
                hit.tier.display_name(),
                hit.confidence,
                hit.label,
                hit.role,
                hit.center_x,
                hit.center_y
            );
            for (idx, alt) in res.alternatives.iter().enumerate() {
                println!(
                    "  alt #{}: [{}] conf={:.2} label={:?} center=({:.1}, {:.1})",
                    idx + 1,
                    alt.tier.display_name(),
                    alt.confidence,
                    alt.label,
                    alt.center_x,
                    alt.center_y
                );
            }
            if execute {
                let ok = execute_click_at(pid, hit.center_x, hit.center_y, MouseButtonKind::Left, 1);
                println!("Executed click: {}", ok);
            } else {
                println!("Dry run (pass --execute to actually click).");
            }
        }
        None => {
            println!("No match found for {:?}", query);
        }
    }
}
