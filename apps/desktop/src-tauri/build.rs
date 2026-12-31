fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=icons");
    // Skip Apple ld's expensive O(N) ICF/string deduplication pass in macOS debug builds
    // (~35-40% faster incremental binary & test linking without touching third-party dep caches or release).
    #[cfg(target_os = "macos")]
    if std::env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-link-arg=-Wl,-no_deduplicate");
    }

    // When `dev-dylib` is enabled, embed rustc's target-libdir as an RPATH so the debug
    // binary resolves `@rpath/libstd-*.dylib` even when launched directly (skipping a
    // second `cargo run` startup pass on every hot restart). Never active in release builds.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if std::env::var_os("CARGO_FEATURE_DEV_DYLIB").is_some()
        && std::env::var("PROFILE").as_deref() == Ok("debug")
    {
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        if let Ok(out) = std::process::Command::new(rustc)
            .args(["--print", "target-libdir"])
            .output()
        {
            if out.status.success() {
                let libdir = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !libdir.is_empty() {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{libdir}");
                }
            }
        }
    }

    tauri_build::build()
}
