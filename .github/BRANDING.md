# Branding, Icons & Repo Moves

This document covers every file and step needed when changing Bugle's **name**, **logo/icons**, **social preview**, or **GitHub owner/organization/repository URL**.

---

## 1. Single Source of Truth (`brand.json`)

[`brand.json`](../brand.json) holds the canonical app name, bundle identifier, MCP server name, and repository/website URLs.

After editing `brand.json`, sync and verify generated config files:

```bash
pnpm brand:sync    # updates tauri.conf.json, Info.plist, apps/desktop/index.html
pnpm brand:check   # verifies everything is in sync (enforced in CI)
```

---

## 2. Logo & App Icons

Canonical vector artwork lives at [`docs/favicon.svg`](../docs/favicon.svg) and is mirrored to:

- `docs/favicon.svg` (landing page & README header)
- `apps/docs/public/favicon.svg` and `apps/docs/src/assets/logo.svg` (Starlight docs site)
- `apps/desktop/src-tauri/icons/icon.svg` (desktop source vector)
- `apps/desktop/src-tauri/icons/{icon.png,32x32.png,64x64.png,128x128.png,128x128@2x.png,icon.icns,icon.ico}` (Tauri bundle icons)

Whenever the logo changes, regenerate the desktop raster/bundle icons **and** the social preview card below.

---

## 3. Social Preview & OpenGraph (`docs/social-preview.png`)

[`docs/social-preview.png`](../docs/social-preview.png) (`1280×640`) is used in two places:

1. **Website link cards:** Referenced via `og:image` / `twitter:image` in [`docs/index.html`](../docs/index.html).
2. **GitHub repository Social preview:** Displayed when sharing the repo URL on X, Slack, Discord, Reddit, or iMessage.

Regenerate it automatically from `brand.json` (`name`, `repoUrl`) and `docs/favicon.svg`:

```bash
pnpm brand:social
```

> **Manual GitHub step:** GitHub does **not** auto-sync a repository's Social preview image from git. After running `pnpm brand:social`, re-upload `docs/social-preview.png` in **GitHub → Settings → General → Social preview → Edit → Upload an image**.

---

## 4. Checklist: Moving to a GitHub Organization or Renaming the Repo

If you transfer the repo (e.g., `H-Huang/bugle` → `org-name/bugle`) or rename it:

1. Update `repoUrl`, `homepageUrl`, `docsSite`, and `docsBasePath` in [`brand.json`](../brand.json) and run `pnpm brand:sync`.
2. Update repository/homepage/release URLs in:
   - [`package.json`](../package.json), [`Cargo.toml`](../Cargo.toml), [`apps/desktop/src-tauri/tauri.conf.json`](../apps/desktop/src-tauri/tauri.conf.json) (updater `endpoints`)
   - [`README.md`](../README.md), [`docs/index.html`](../docs/index.html) (including `og:image` / `twitter:image`), [`apps/docs/`](../apps/docs/), [`.github/ISSUE_TEMPLATE/config.yml`](ISSUE_TEMPLATE/config.yml)
   - [`scripts/install-macos.sh`](../scripts/install-macos.sh), [`scripts/install-linux.sh`](../scripts/install-linux.sh), [`scripts/install-windows.ps1`](../scripts/install-windows.ps1) (`BUGLE_REPO` default)
3. Regenerate the social preview card with `pnpm brand:social` and re-upload [`docs/social-preview.png`](../docs/social-preview.png) in **Settings → General → Social preview**.
4. Verify `pnpm brand:check` and `pnpm guide:check` pass, and ensure the `bugle-ci-linux` GHCR package under the new owner/org is set to **Public** so external fork PRs can run Linux CI.
