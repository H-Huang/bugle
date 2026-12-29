//! Pure-Rust, zero-Tauri logic shared by `computer-hud-desktop`.
//!
//! Keeping non-GUI state machines, migrations, parsers, and formatting/routing helpers in this
//! lightweight crate lets unit tests build and run in ~1-2s in `target-core` without Tauri,
//! WebKit, Whisper, llama.cpp, or Metal dependencies.

pub mod dictation_policy;
pub mod my_data;
pub mod personal_lora;
pub mod settings_migration;
pub mod text_helpers;
pub mod user_profile;
pub mod voice_flag;
