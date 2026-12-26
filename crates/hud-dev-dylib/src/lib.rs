//! Dev-only dynamic library container (Bevy `dynamic_linking` pattern).
//!
//! Force-links heavy, unchanging third-party dependencies (and all their transitive
//! crates such as `objc2-foundation`, `wry`, `tao`, `candle-nn`, `whisper-rs-sys`,
//! `ort-sys`, `libsqlite3-sys`, `rustls`, `hyper`, etc.) into a single shared library
//! (`libhud_dev_dylib.dylib` / `.so` / `.dll`) that is built once and reused across
//! incremental `pnpm dev` rebuilds.
//!
//! Workspace crates are intentionally excluded so editing any workspace crate never
//! triggers a re-link of this dylib.

#![allow(unused_extern_crates)]

extern crate anyhow;
extern crate async_trait;
extern crate axum;
extern crate base64;
extern crate candle_core;
extern crate candle_transformers;
extern crate chrono;
extern crate cpal;
extern crate dirs;
extern crate futures_util;
extern crate hound;
extern crate image;
extern crate keyring;
extern crate ort;
extern crate parking_lot;
extern crate rand;
extern crate regex;
extern crate reqwest;
extern crate serde;
extern crate serde_json;
extern crate tauri;
extern crate tauri_plugin_clipboard_manager;
extern crate tauri_plugin_global_shortcut;
extern crate tauri_plugin_opener;
extern crate tokenizers;
extern crate tokio;
extern crate tower_http;
extern crate tracing;
extern crate tracing_subscriber;
extern crate uuid;
extern crate whisper_rs;
extern crate xcap;

#[cfg(not(target_os = "macos"))]
extern crate active_win_pos_rs;
#[cfg(not(target_os = "macos"))]
extern crate arboard;
