# Cached Ubuntu 24.04 Linux build & headless X11/D-Bus/AT-SPI2 test image for Bugle.
# Matches GitHub Actions `ubuntu-latest` (`rust-linux` job in `.github/workflows/ci.yml`).
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# 1. Native Tauri, Audio (ALSA/PipeWire), Screen Capture (Wayland/X11/GBM), and headless test tools.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      build-essential \
      cmake \
      clang \
      lld \
      libclang-dev \
      pkg-config \
      libssl-dev \
      libasound2-dev \
      libwebkit2gtk-4.1-dev \
      libgtk-3-dev \
      libayatana-appindicator3-dev \
      librsvg2-dev \
      libdbus-1-dev \
      libpipewire-0.3-dev \
      libspa-0.2-dev \
      libgbm-dev \
      libdrm-dev \
      libwayland-dev \
      libx11-dev \
      libxcb1-dev \
      libxcb-randr0-dev \
      libxcb-shm0-dev \
      libxcb-xfixes0-dev \
      libxrandr-dev \
      libxdo-dev \
      patchelf \
      xvfb \
      dbus-x11 \
      at-spi2-core \
      xdotool \
      xclip \
      xsel \
      x11-utils \
      zstd \
    && rm -rf /var/lib/apt/lists/*

# 2. Bake Rust 1.101.0 + clippy directly into the image (matching rust-toolchain.toml) so test runs start in <1s.
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y \
      --default-toolchain 1.101.0 \
      --profile minimal \
      --component clippy,rustfmt \
    && rustc --version \
    && cargo clippy --version

WORKDIR /work
