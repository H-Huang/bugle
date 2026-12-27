//! Stitches 1–9 recent UI keyframes into a single compact, slot-numbered JPEG contact sheet
//! so multimodal AI agents can visually scan an entire 30–180 second UI sequence in one MCP call.

use anyhow::{anyhow, Result};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use std::io::Cursor;

const MAX_CONTACT_SHEET_TILES: usize = 9;
const TILE_GAP_PX: u32 = 8;
const BG_COLOR: Rgb<u8> = Rgb([18, 20, 26]);
const BADGE_BG: Rgb<u8> = Rgb([15, 23, 42]);
const BADGE_BORDER: Rgb<u8> = Rgb([56, 189, 248]);
const BADGE_FG: Rgb<u8> = Rgb([255, 255, 255]);

/// Minimal crisp 5x7 bitmap glyphs for digits '0'..'9' (zero external font dependencies).
const DIGIT_GLYPHS: [[u8; 7]; 10] = [
    [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110], // 0
    [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110], // 1
    [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111], // 2
    [0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110], // 3
    [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010], // 4
    [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110], // 5
    [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110], // 6
    [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000], // 7
    [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110], // 8
    [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100], // 9
];

fn grid_dimensions(count: usize) -> (u32, u32) {
    match count {
        0 | 1 => (1, 1),
        2 => (2, 1),
        3 => (3, 1),
        4 => (2, 2),
        5 | 6 => (3, 2),
        _ => (3, 3),
    }
}

fn draw_slot_badge(canvas: &mut RgbImage, tile_x: u32, tile_y: u32, slot: usize) {
    let label = slot.to_string();
    let digits: Vec<usize> = label
        .bytes()
        .filter_map(|b| (b.is_ascii_digit()).then_some((b - b'0') as usize))
        .collect();
    if digits.is_empty() {
        return;
    }

    let scale = 3u32;
    let glyph_w = 5 * scale;
    let glyph_h = 7 * scale;
    let char_gap = 4u32;
    let pad_x = 8u32;
    let pad_y = 6u32;
    let total_text_w =
        (digits.len() as u32) * glyph_w + (digits.len().saturating_sub(1) as u32) * char_gap;
    let badge_w = total_text_w + pad_x * 2;
    let badge_h = glyph_h + pad_y * 2;

    let bx0 = tile_x + 8;
    let by0 = tile_y + 8;
    let bx1 = (bx0 + badge_w).min(canvas.width());
    let by1 = (by0 + badge_h).min(canvas.height());

    for y in by0..by1 {
        for x in bx0..bx1 {
            let is_border = x < bx0 + 2 || x + 2 >= bx1 || y < by0 + 2 || y + 2 >= by1;
            canvas.put_pixel(x, y, if is_border { BADGE_BORDER } else { BADGE_BG });
        }
    }

    let mut cursor_x = bx0 + pad_x;
    let cursor_y = by0 + pad_y;
    for d in digits {
        let glyph = DIGIT_GLYPHS[d];
        for (row_idx, bits) in glyph.iter().enumerate() {
            for col_idx in 0..5u32 {
                if (bits & (1 << (4 - col_idx))) != 0 {
                    let px = cursor_x + col_idx * scale;
                    let py = cursor_y + (row_idx as u32) * scale;
                    for dy in 0..scale {
                        for dx in 0..scale {
                            if px + dx < canvas.width() && py + dy < canvas.height() {
                                canvas.put_pixel(px + dx, py + dy, BADGE_FG);
                            }
                        }
                    }
                }
            }
        }
        cursor_x += glyph_w + char_gap;
    }
}

/// Builds a compact grid JPEG contact sheet from up to 9 `(slot_number, encoded_image_bytes)` pairs.
/// Returns `(jpeg_bytes, width, height)`.
pub fn build_contact_sheet_jpeg(frames: &[(usize, &[u8])]) -> Result<(Vec<u8>, u32, u32)> {
    let mut decoded: Vec<(usize, RgbImage)> = Vec::new();
    for (slot, raw) in frames.iter().take(MAX_CONTACT_SHEET_TILES) {
        if raw.is_empty() {
            continue;
        }
        if let Ok(img) = image::load_from_memory(raw) {
            decoded.push((*slot, img.to_rgb8()));
        }
    }
    if decoded.is_empty() {
        return Err(anyhow!("no decodable frames available for contact sheet"));
    }

    let (cols, rows) = grid_dimensions(decoded.len());
    let tile_w: u32 = match cols {
        1 => 1024,
        2 => 700,
        _ => 480,
    };
    // Preserve typical desktop aspect ratio (~16:10) cleanly while letter-boxing any portrait tiles.
    let first = &decoded[0].1;
    let aspect = (first.height() as f32 / first.width().max(1) as f32).clamp(0.45, 0.85);
    let tile_h: u32 = ((tile_w as f32) * aspect).round().max(240.0) as u32;

    let canvas_w = cols * tile_w + (cols + 1) * TILE_GAP_PX;
    let canvas_h = rows * tile_h + (rows + 1) * TILE_GAP_PX;
    let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, BG_COLOR);

    for (idx, (slot, img)) in decoded.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let tile_x = TILE_GAP_PX + col * (tile_w + TILE_GAP_PX);
        let tile_y = TILE_GAP_PX + row * (tile_h + TILE_GAP_PX);

        let scale = (tile_w as f32 / img.width().max(1) as f32)
            .min(tile_h as f32 / img.height().max(1) as f32);
        let dst_w = ((img.width() as f32) * scale).round().max(1.0) as u32;
        let dst_h = ((img.height() as f32) * scale).round().max(1.0) as u32;
        let resized = image::imageops::resize(img, dst_w, dst_h, FilterType::Triangle);

        let off_x = tile_x + (tile_w.saturating_sub(dst_w)) / 2;
        let off_y = tile_y + (tile_h.saturating_sub(dst_h)) / 2;
        image::imageops::overlay(&mut canvas, &resized, i64::from(off_x), i64::from(off_y));
        draw_slot_badge(&mut canvas, tile_x, tile_y, *slot);
    }

    let mut out = Vec::with_capacity(128 * 1024);
    let mut enc = JpegEncoder::new_with_quality(Cursor::new(&mut out), 80);
    enc.encode(
        canvas.as_raw(),
        canvas.width(),
        canvas.height(),
        image::ExtendedColorType::Rgb8,
    )?;
    Ok((out, canvas.width(), canvas.height()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_jpeg(color: Rgb<u8>) -> Vec<u8> {
        let img = RgbImage::from_pixel(320, 200, color);
        let mut buf = Vec::new();
        JpegEncoder::new_with_quality(Cursor::new(&mut buf), 75)
            .encode(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)
            .unwrap();
        buf
    }

    #[test]
    fn builds_valid_four_tile_contact_sheet_jpeg() {
        let f1 = sample_jpeg(Rgb([200, 40, 40]));
        let f2 = sample_jpeg(Rgb([40, 200, 40]));
        let f3 = sample_jpeg(Rgb([40, 40, 200]));
        let f4 = sample_jpeg(Rgb([200, 200, 40]));
        let frames: Vec<(usize, &[u8])> = vec![(1, &f1), (2, &f2), (3, &f3), (4, &f4)];

        let (jpeg, w, h) = build_contact_sheet_jpeg(&frames).unwrap();
        assert!(w > 1000 && h > 500);
        let decoded = image::load_from_memory(&jpeg).expect("contact sheet must be valid JPEG");
        assert_eq!(decoded.width(), w);
        assert_eq!(decoded.height(), h);
    }
}
