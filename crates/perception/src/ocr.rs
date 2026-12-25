use anyhow::Result;

pub trait OcrEngine: Send + Sync {
    fn extract_text(&self, image_bytes: &[u8]) -> Result<Option<String>>;
}

#[derive(Default)]
pub struct DefaultOcrEngine;

impl OcrEngine for DefaultOcrEngine {
    fn extract_text(&self, image_bytes: &[u8]) -> Result<Option<String>> {
        #[cfg(target_os = "macos")]
        {
            // Apple Vision OCR is always available on macOS; when it returns None on a blank
            // or media-only screen, return immediately instead of spawning `tesseract`.
            Ok(crate::macos_ffi::vision_ocr(image_bytes))
        }

        // Cross-platform fallback: tesseract CLI if installed on PATH
        #[cfg(not(target_os = "macos"))]
        Ok(run_tesseract_fallback(image_bytes))
    }
}

#[cfg(not(target_os = "macos"))]
fn run_tesseract_fallback(image_bytes: &[u8]) -> Option<String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut cmd = Command::new("tesseract");
    cmd.args(["stdin", "stdout", "--psm", "6"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn().ok()?;

    // Feed stdin on a background thread so large images never deadlock against stdout pipe fill.
    let writer = child.stdin.take().map(|mut stdin| {
        let owned = image_bytes.to_vec();
        std::thread::spawn(move || {
            let _ = stdin.write_all(&owned);
        })
    });
    let output = child.wait_with_output().ok()?;
    if let Some(handle) = writer {
        let _ = handle.join();
    }
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};
    use std::io::Cursor;

    #[test]
    #[ignore = "cold-boots macOS Vision framework (~4s); run via `cargo t-all`"]
    fn ocr_engine_handles_blank_image_without_error() {
        let img = ImageBuffer::from_fn(128, 64, |_, _| Rgb([255u8, 255u8, 255u8]));
        let mut buf = Cursor::new(Vec::new());
        let mut enc = image::codecs::jpeg::JpegEncoder::new(&mut buf);
        enc.encode(img.as_raw(), 128, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        let engine = DefaultOcrEngine;
        let res = engine.extract_text(&buf.into_inner());
        assert!(res.is_ok());
    }
}
