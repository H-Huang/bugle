<#
.SYNOPSIS
  One-line Windows installer for Bugle.

.DESCRIPTION
  Downloads the signed Bugle NSIS installer from GitHub Releases, verifies its
  SHA-256 checksum against SHA256SUMS.txt, clears the Mark-of-the-Web flag, and
  launches the installer.

.EXAMPLE
  irm https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-windows.ps1 | iex

.EXAMPLE
  .\scripts\install-windows.ps1 -Version beta

.EXAMPLE
  .\scripts\install-windows.ps1 -Version v0.1.0 -Silent
#>
[CmdletBinding()]
param(
  [string]$Version = $(if ($env:BUGLE_VERSION) { $env:BUGLE_VERSION } else { "latest" }),
  [string]$Repo = $(if ($env:BUGLE_REPO) { $env:BUGLE_REPO } else { "H-Huang/bugle" }),
  [string]$ApiBase = $(if ($env:BUGLE_API_BASE) { $env:BUGLE_API_BASE } else { "https://api.github.com" }),
  [string]$DownloadBase = $(if ($env:BUGLE_DOWNLOAD_BASE) { $env:BUGLE_DOWNLOAD_BASE } else { "https://github.com" }),
  [switch]$Silent
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Ensure TLS 1.2 is enabled on Windows PowerShell 5.1.
try {
  [Net.ServicePointManager]::SecurityProtocol = `
    [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
  # Newer PowerShell versions negotiate TLS automatically.
}

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "Bugle for Windows requires 64-bit Windows 10 or 11 (x64)."
}

$headers = @{
  "Accept"     = "application/vnd.github+json"
  "User-Agent" = "bugle-windows-installer"
}

$apiBaseTrimmed = $ApiBase.TrimEnd("/")
$downloadBaseTrimmed = $DownloadBase.TrimEnd("/")

$normalizedVersion = $Version.Trim()
if ($normalizedVersion -match '^(--)?(beta|nightly)$') {
  $channel = $Matches[2]
  $manifestUrl = "$downloadBaseTrimmed/$Repo/releases/download/$channel/latest.json"
  Write-Host "==> Resolving latest $channel release..."
  $manifest = Invoke-RestMethod -Uri $manifestUrl -Headers $headers
  if (-not $manifest.version) {
    throw "No published $channel release manifest found at $manifestUrl."
  }
  $resolved = [string]$manifest.version
  if (-not $resolved.StartsWith("v")) {
    $resolved = "v$resolved"
  }
  $normalizedVersion = $resolved
}

$apiUrl = if ($normalizedVersion -eq "latest") {
  "$apiBaseTrimmed/repos/$Repo/releases/latest"
} else {
  "$apiBaseTrimmed/repos/$Repo/releases/tags/$normalizedVersion"
}

Write-Host "==> Looking up Bugle release ($normalizedVersion, windows x64)..."
try {
  $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers
} catch {
  throw "Could not fetch release metadata from $apiUrl. Check that a public GitHub Release exists for '$normalizedVersion'."
}

$assets = @($release.assets)
$installerAsset = $assets | Where-Object { $_.name -like "*-setup.exe" } | Select-Object -First 1
if (-not $installerAsset) {
  $installerAsset = $assets | Where-Object { $_.name -like "*.exe" } | Select-Object -First 1
}
if (-not $installerAsset -or -not $installerAsset.browser_download_url) {
  throw "No Windows installer (*-setup.exe) was found in release '$normalizedVersion'."
}

$checksumsAsset = $assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1

$tmpDir = Join-Path ([IO.Path]::GetTempPath()) ("bugle-install-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
  $installerName = [string]$installerAsset.name
  $installerPath = Join-Path $tmpDir $installerName

  Write-Host "==> Downloading $installerName..."
  Invoke-WebRequest -Uri $installerAsset.browser_download_url -OutFile $installerPath -Headers $headers -UseBasicParsing

  if ($checksumsAsset -and $checksumsAsset.browser_download_url) {
    Write-Host "==> Verifying SHA-256 checksum..."
    $checksumsPath = Join-Path $tmpDir "SHA256SUMS.txt"
    Invoke-WebRequest -Uri $checksumsAsset.browser_download_url -OutFile $checksumsPath -Headers $headers -UseBasicParsing
    $expectedLine = Get-Content -Path $checksumsPath | Where-Object {
      ($_ -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') -and ($Matches[2] -eq $installerName)
    } | Select-Object -First 1

    if ($expectedLine -and ($expectedLine -match '^\s*([0-9a-fA-F]{64})\s+')) {
      $expectedSha = $Matches[1].ToLowerInvariant()
      $actualSha = (Get-FileHash -Path $installerPath -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($actualSha -ne $expectedSha) {
        throw "SHA-256 checksum mismatch for $installerName! Expected $expectedSha, got $actualSha."
      }
      Write-Host ("    SHA-256 verified ({0}…)." -f $actualSha.Substring(0, 12))
    } else {
      Write-Host "    Warning: $installerName not listed in SHA256SUMS.txt; continuing."
    }
  }

  $runningOnWindows = ($PSVersionTable.PSVersion.Major -lt 6) -or $IsWindows
  if ($runningOnWindows -and (Get-Command Unblock-File -ErrorAction SilentlyContinue)) {
    try {
      Unblock-File -Path $installerPath -ErrorAction SilentlyContinue
    } catch {
      # Ignore on non-NTFS filesystems (e.g. FAT32/exFAT/network shares).
    }
  }

  Write-Host "==> Launching Bugle installer..."
  $procArgs = if ($Silent) { @("/S") } else { @() }
  if ($procArgs.Count -gt 0) {
    $proc = Start-Process -FilePath $installerPath -ArgumentList $procArgs -Wait -PassThru
  } else {
    $proc = Start-Process -FilePath $installerPath -Wait -PassThru
  }

  if ($proc -and $proc.ExitCode -ne 0) {
    throw "Bugle installer exited with code $($proc.ExitCode)."
  }

  Write-Host ""
  Write-Host "Bugle installation complete."
} finally {
  Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
