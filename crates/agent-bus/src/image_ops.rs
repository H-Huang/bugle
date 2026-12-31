//! Image cropping, optional lossless PNG re-encoding, resizing, and visual dark/light
//! appearance detection for `capture_screen`, `get_snapshot_frame`, and `get_recent_moments`.

use anyhow::{anyhow, Result};
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageEncoder, RgbImage};
use serde_json::Value;
use std::borrow::Cow;
use std::io::Cursor;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CropSpec {
    /// Trims typical OS/browser top chrome (~9%) and bottom dock/status bar (~5%).
    Content,
    /// Normalized bounding box in `[0.0, 1.0]` coordinates.
    Rect { x: f32, y: f32, w: f32, h: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFormatOpt {
    #[default]
    Jpeg,
    Png,
}

impl ImageFormatOpt {
    pub fn mime_type(self) -> &'static str {
        match self {
            ImageFormatOpt::Jpeg => "image/jpeg",
            ImageFormatOpt::Png => "image/png",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ImageProcessOptions {
    pub crop: Option<CropSpec>,
    pub max_width: Option<u32>,
    pub format: Option<ImageFormatOpt>,
}

impl ImageProcessOptions {
    pub fn needs_transform(&self, orig_mime: &str) -> bool {
        if self.crop.is_some() || self.max_width.is_some() {
            return true;
        }
        match self.format {
            Some(fmt) => !orig_mime.eq_ignore_ascii_case(fmt.mime_type()),
            None => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProcessedImage {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub width: u32,
    pub height: u32,
    pub cropped: bool,
    pub appearance: &'static str,
}

/// Parses optional `crop`, `maxWidth`, and `format` arguments from an MCP tool call.
pub fn parse_image_process_options(args: &Value) -> std::result::Result<ImageProcessOptions, String> {
    let crop = match args.get("crop") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim().to_ascii_lowercase();
            if trimmed.is_empty() || trimmed == "none" || trimmed == "full" {
                None
            } else if trimmed == "content" {
                Some(CropSpec::Content)
            } else {
                return Err(format!(
                    "invalid crop value '{s}': expected 'content' or {{ x, y, w, h }} in 0..1"
                ));
            }
        }
        Some(Value::Object(map)) => {
            let x = map
                .get("x")
                .and_then(Value::as_f64)
                .ok_or_else(|| "crop object missing numeric 'x'".to_string())?
                as f32;
            let y = map
                .get("y")
                .and_then(Value::as_f64)
                .ok_or_else(|| "crop object missing numeric 'y'".to_string())?
                as f32;
            let w = map
                .get("w")
                .or_else(|| map.get("width"))
                .and_then(Value::as_f64)
                .ok_or_else(|| "crop object missing numeric 'w'".to_string())?
                as f32;
            let h = map
                .get("h")
                .or_else(|| map.get("height"))
                .and_then(Value::as_f64)
                .ok_or_else(|| "crop object missing numeric 'h'".to_string())?
                as f32;
            if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite())
                || w <= 0.0
                || h <= 0.0
                || x < 0.0
                || y < 0.0
                || x >= 1.0
                || y >= 1.0
            {
                return Err("crop rect values must be finite normalized coordinates in [0, 1] with positive w/h".to_string());
            }
            Some(CropSpec::Rect { x, y, w, h })
        }
        Some(_) => {
            return Err("invalid crop: expected 'content' or { x, y, w, h }".to_string());
        }
    };

    let max_width = args
        .get("maxWidth")
        .and_then(Value::as_u64)
        .map(|v| (v as u32).clamp(200, 3840));

    let format = match args.get("format").and_then(Value::as_str) {
        None => None,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "jpeg" | "jpg" => Some(ImageFormatOpt::Jpeg),
            "png" => Some(ImageFormatOpt::Png),
            other => {
                return Err(format!(
                    "invalid format '{other}': expected 'jpeg' or 'png'"
                ));
            }
        },
    };

    Ok(ImageProcessOptions {
        crop,
        max_width,
        format,
    })
}

/// Estimates visual dark/light appearance from a decoded image by sampling a
/// uniform grid of pixels and computing the median perceived Rec.709 luminance.
pub fn detect_dynamic_image_appearance(img: &DynamicImage) -> &'static str {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return "unknown";
    }
    let cols = 18u32.min(w);
    let rows = 12u32.min(h);
    let mut lumas = Vec::with_capacity((cols * rows) as usize);
    for r in 0..rows {
        let y = ((r as u64 * h as u64) / rows as u64).min((h - 1) as u64) as u32;
        for c in 0..cols {
            let x = ((c as u64 * w as u64) / cols as u64).min((w - 1) as u64) as u32;
            let p = img.get_pixel(x, y);
            let luma = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0;
            lumas.push(luma);
        }
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let median = lumas[lumas.len() / 2];
    if median < 0.44 {
        "dark"
    } else if median > 0.56 {
        "light"
    } else {
        "mixed"
    }
}

/// Fast appearance detection from encoded JPEG/PNG bytes.
pub fn detect_image_bytes_appearance(raw_bytes: &[u8]) -> Option<&'static str> {
    let img = image::load_from_memory(raw_bytes).ok()?;
    Some(detect_dynamic_image_appearance(&img))
}

fn compute_crop_bounds(w: u32, h: u32, spec: CropSpec) -> (u32, u32, u32, u32) {
    match spec {
        CropSpec::Content => {
            let top = ((h as f32) * 0.09).round() as u32;
            let bottom = ((h as f32) * 0.05).round() as u32;
            if h > top + bottom + 48 {
                (0, top, w, h - top - bottom)
            } else {
                (0, 0, w, h)
            }
        }
        CropSpec::Rect {
            x,
            y,
            w: rw,
            h: rh,
        } => {
            let px = ((x.clamp(0.0, 0.99)) * w as f32).floor() as u32;
            let py = ((y.clamp(0.0, 0.99)) * h as f32).floor() as u32;
            let max_w = w.saturating_sub(px).max(1);
            let max_h = h.saturating_sub(py).max(1);
            let pw = ((rw * w as f32).round() as u32).clamp(16.min(max_w), max_w);
            let ph = ((rh * h as f32).round() as u32).clamp(16.min(max_h), max_h);
            (px, py, pw, ph)
        }
    }
}

fn crop_rgb24(rgb: &[u8], w: u32, cx: u32, cy: u32, cw: u32, ch: u32) -> Vec<u8> {
    let src_stride = w as usize * 3;
    let dst_stride = cw as usize * 3;
    let x_off = cx as usize * 3;
    let mut out = vec![0u8; dst_stride * ch as usize];
    for row in 0..ch as usize {
        let src_start = (cy as usize + row) * src_stride + x_off;
        let dst_start = row * dst_stride;
        out[dst_start..dst_start + dst_stride]
            .copy_from_slice(&rgb[src_start..src_start + dst_stride]);
    }
    out
}

fn encode_rgb24(
    rgb: &[u8],
    width: u32,
    height: u32,
    target_fmt: ImageFormatOpt,
    jpeg_quality: u8,
) -> Result<Vec<u8>> {
    match target_fmt {
        ImageFormatOpt::Png => {
            // Fast zlib + Sub row filter gives 4-6x faster lossless PNG encoding on screenshots
            // compared to default Adaptive/level-6 compression while remaining 100% lossless.
            let mut out = Cursor::new(Vec::with_capacity((width as usize * height as usize) / 2));
            let enc = PngEncoder::new_with_quality(
                &mut out,
                CompressionType::Fast,
                PngFilterType::Sub,
            );
            enc.write_image(rgb, width, height, image::ExtendedColorType::Rgb8)
                .map_err(|e| anyhow!("PNG encode failed: {e}"))?;
            Ok(out.into_inner())
        }
        ImageFormatOpt::Jpeg => perception::encode_rgb_jpeg(rgb, width, height, jpeg_quality)
            .map_err(|e| anyhow!("JPEG encode failed: {e}")),
    }
}

/// Crops, resizes, and encodes unencoded packed RGB24 pixels in a single pass with zero
/// intermediate JPEG encode/decode round-trip (so `format: "png"` is genuinely lossless).
pub fn process_rgb_pixels(
    rgb: &[u8],
    width: u32,
    height: u32,
    opts: &ImageProcessOptions,
    jpeg_quality: u8,
) -> Result<ProcessedImage> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    if width == 0 || height == 0 || rgb.len() < expected {
        return Err(anyhow!("invalid RGB buffer for image processing"));
    }

    let mut working: Cow<'_, [u8]> = Cow::Borrowed(&rgb[..expected]);
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cropped = false;

    if let Some(spec) = opts.crop {
        let (cx, cy, cw, ch) = compute_crop_bounds(cur_w, cur_h, spec);
        if cw < cur_w || ch < cur_h || cx > 0 || cy > 0 {
            working = Cow::Owned(crop_rgb24(&working, cur_w, cx, cy, cw, ch));
            cur_w = cw;
            cur_h = ch;
            cropped = true;
        }
    }

    if let Some(mw) = opts.max_width {
        if cur_w > mw && cur_w > 0 {
            if cur_w >= cur_h {
                let (resized, rw, rh) =
                    perception::downsample_pixels_to_rgb(&working, cur_w, cur_h, 3, mw);
                working = Cow::Owned(resized);
                cur_w = rw;
                cur_h = rh;
            } else {
                let target_h = ((cur_h as u64 * mw as u64) / cur_w as u64).max(1) as u32;
                let buf = RgbImage::from_raw(cur_w, cur_h, working.into_owned())
                    .ok_or_else(|| anyhow!("failed to build RGB buffer for portrait resize"))?;
                let resized =
                    image::imageops::resize(&buf, mw, target_h, FilterType::Triangle);
                cur_w = mw;
                cur_h = target_h;
                working = Cow::Owned(resized.into_raw());
            }
        }
    }

    let appearance = perception::detect_rgb_appearance(&working, cur_w, cur_h);
    let target_fmt = opts.format.unwrap_or(ImageFormatOpt::Jpeg);
    let bytes = encode_rgb24(&working, cur_w, cur_h, target_fmt, jpeg_quality)?;

    Ok(ProcessedImage {
        bytes,
        mime_type: target_fmt.mime_type().to_string(),
        width: cur_w,
        height: cur_h,
        cropped,
        appearance,
    })
}

/// Crops, resizes, and/or re-encodes an image according to `opts`, also computing
/// its detected visual appearance (`"dark"`, `"light"`, or `"mixed"`).
/// When `!opts.needs_transform(orig_mime)` and both `known_dims` and `known_appearance`
/// are supplied, skips decoding the encoded bytes completely (zero-copy passthrough).
pub fn process_image_bytes_with_hint(
    raw_bytes: &[u8],
    orig_mime: &str,
    known_dims: Option<(u32, u32)>,
    known_appearance: Option<&'static str>,
    opts: &ImageProcessOptions,
) -> Result<ProcessedImage> {
    if !opts.needs_transform(orig_mime) {
        if let (Some((w, h)), Some(appearance)) = (known_dims, known_appearance) {
            if w > 0 && h > 0 {
                return Ok(ProcessedImage {
                    bytes: raw_bytes.to_vec(),
                    mime_type: orig_mime.to_string(),
                    width: w,
                    height: h,
                    cropped: false,
                    appearance,
                });
            }
        }
    }

    let decoded = image::load_from_memory(raw_bytes)
        .map_err(|e| anyhow!("failed to decode screenshot image: {e}"))?;
    let (orig_w, orig_h) = decoded.dimensions();

    if !opts.needs_transform(orig_mime) {
        let appearance = known_appearance.unwrap_or_else(|| detect_dynamic_image_appearance(&decoded));
        return Ok(ProcessedImage {
            bytes: raw_bytes.to_vec(),
            mime_type: orig_mime.to_string(),
            width: orig_w,
            height: orig_h,
            cropped: false,
            appearance,
        });
    }

    let mut working = decoded;
    let mut cropped = false;

    if let Some(spec) = opts.crop {
        let (w, h) = working.dimensions();
        let (cx, cy, cw, ch) = compute_crop_bounds(w, h, spec);
        if cw < w || ch < h || cx > 0 || cy > 0 {
            working = working.crop_imm(cx, cy, cw, ch);
            cropped = true;
        }
    }

    if let Some(mw) = opts.max_width {
        let (w, h) = working.dimensions();
        if w > mw && w > 0 {
            let target_h = ((h as u64 * mw as u64) / w as u64).max(1) as u32;
            working = working.resize_exact(mw, target_h, FilterType::Triangle);
        }
    }

    let (out_w, out_h) = working.dimensions();
    let target_fmt = opts.format.unwrap_or_else(|| {
        if orig_mime.eq_ignore_ascii_case("image/png") {
            ImageFormatOpt::Png
        } else {
            ImageFormatOpt::Jpeg
        }
    });

    let rgb = working.to_rgb8();
    let appearance = perception::detect_rgb_appearance(rgb.as_raw(), out_w, out_h);
    let bytes = encode_rgb24(rgb.as_raw(), out_w, out_h, target_fmt, 85)?;

    Ok(ProcessedImage {
        bytes,
        mime_type: target_fmt.mime_type().to_string(),
        width: out_w,
        height: out_h,
        cropped,
        appearance,
    })
}

/// Crops, resizes, and/or re-encodes an image according to `opts`, also computing
/// its detected visual appearance (`"dark"`, `"light"`, or `"mixed"`).
pub fn process_image_bytes(
    raw_bytes: &[u8],
    orig_mime: &str,
    opts: &ImageProcessOptions,
) -> Result<ProcessedImage> {
    process_image_bytes_with_hint(raw_bytes, orig_mime, None, None, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::jpeg::JpegEncoder;
    use image::{Rgb, RgbImage};
    use serde_json::json;

    fn make_solid_jpeg(w: u32, h: u32, color: Rgb<u8>) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, color);
        let mut buf = Cursor::new(Vec::new());
        JpegEncoder::new_with_quality(&mut buf, 90)
            .encode(img.as_raw(), w, h, image::ExtendedColorType::Rgb8)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn detects_dark_and_light_images_accurately() {
        let dark = make_solid_jpeg(200, 120, Rgb([12, 18, 30]));
        let light = make_solid_jpeg(200, 120, Rgb([245, 248, 252]));
        assert_eq!(detect_image_bytes_appearance(&dark), Some("dark"));
        assert_eq!(detect_image_bytes_appearance(&light), Some("light"));
    }

    #[test]
    fn crop_content_and_png_reencode_work() {
        let src = make_solid_jpeg(1000, 600, Rgb([20, 30, 50]));
        let opts = parse_image_process_options(&json!({
            "crop": "content",
            "maxWidth": 500,
            "format": "png"
        }))
        .unwrap();
        let res = process_image_bytes(&src, "image/jpeg", &opts).unwrap();
        assert!(res.cropped);
        assert_eq!(res.mime_type, "image/png");
        assert_eq!(res.width, 500);
        assert!(res.height < 300);
        assert_eq!(res.appearance, "dark");
        // PNG magic header
        assert_eq!(&res.bytes[0..4], b"\x89PNG");
    }

    #[test]
    fn crop_normalized_rect_and_validation() {
        let src = make_solid_jpeg(800, 400, Rgb([240, 240, 240]));
        let opts = parse_image_process_options(&json!({
            "crop": { "x": 0.25, "y": 0.5, "w": 0.5, "h": 0.5 }
        }))
        .unwrap();
        let res = process_image_bytes(&src, "image/jpeg", &opts).unwrap();
        assert!(res.cropped);
        assert_eq!(res.width, 400);
        assert_eq!(res.height, 200);
        assert_eq!(res.appearance, "light");

        // Reject invalid crop rect and invalid format
        assert!(parse_image_process_options(&json!({ "crop": { "x": -0.1, "y": 0.0, "w": 0.5, "h": 0.5 } })).is_err());
        assert!(parse_image_process_options(&json!({ "format": "gif" })).is_err());
    }

    #[test]
    fn process_rgb_pixels_produces_true_lossless_png_and_supports_portrait_resize() {
        // Distinct upper/lower halves so cropping selects an exact color without JPEG bleed.
        let (w, h) = (400u32, 600u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 3;
                if y < 300 {
                    rgb[off] = 17;
                    rgb[off + 1] = 23;
                    rgb[off + 2] = 41;
                } else {
                    rgb[off] = 241;
                    rgb[off + 1] = 244;
                    rgb[off + 2] = 249;
                }
            }
        }

        // Crop exact bottom half and encode as lossless PNG (zero JPEG round-trip).
        let opts = parse_image_process_options(&json!({
            "crop": { "x": 0.0, "y": 0.5, "w": 1.0, "h": 0.5 },
            "format": "png"
        }))
        .unwrap();
        let res = process_rgb_pixels(&rgb, w, h, &opts, 80).unwrap();
        assert!(res.cropped);
        assert_eq!(res.mime_type, "image/png");
        assert_eq!((res.width, res.height), (400, 300));
        assert_eq!(res.appearance, "light");
        assert_eq!(&res.bytes[0..4], b"\x89PNG");
        let decoded = image::load_from_memory(&res.bytes).unwrap().to_rgb8();
        assert_eq!(decoded.get_pixel(10, 10), &Rgb([241, 244, 249]));

        // Portrait maxWidth bounds width (not height).
        let portrait_opts = parse_image_process_options(&json!({
            "maxWidth": 200
        }))
        .unwrap();
        let portrait = process_rgb_pixels(&rgb, w, h, &portrait_opts, 80).unwrap();
        assert!(!portrait.cropped);
        assert_eq!(portrait.mime_type, "image/jpeg");
        assert_eq!((portrait.width, portrait.height), (200, 300));
    }

    #[test]
    fn process_image_bytes_with_hint_skips_decode_on_passthrough() {
        let sentinel = b"not-a-real-jpeg-passthrough";
        let opts = ImageProcessOptions::default();
        let res = process_image_bytes_with_hint(
            sentinel,
            "image/jpeg",
            Some((1440, 900)),
            Some("dark"),
            &opts,
        )
        .unwrap();
        assert_eq!(res.bytes, sentinel);
        assert_eq!((res.width, res.height), (1440, 900));
        assert_eq!(res.appearance, "dark");
        assert!(!res.cropped);
    }
}
