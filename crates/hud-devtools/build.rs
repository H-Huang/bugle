fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Skip Apple ld's O(N) ICF/deduplication pass on macOS debug test binaries (~35% faster link).
    #[cfg(target_os = "macos")]
    if std::env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-link-arg=-Wl,-no_deduplicate");
    }
}
