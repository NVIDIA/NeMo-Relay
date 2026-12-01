# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

[CmdletBinding()]
param(
    [string]$InstallDir,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'

$Repository = 'NVIDIA/NeMo-Relay'
$GitHubUrl = "https://github.com/$Repository"
$GitHubApiUrl = "https://api.github.com/repos/$Repository"

function Show-Usage {
    @'
Install the NeMo Relay CLI from GitHub Releases.

Usage:
  irm https://raw.githubusercontent.com/NVIDIA/NeMo-Relay/main/install.ps1 | iex
  .\install.ps1 [-InstallDir DIR] [-Help]

Environment:
  NEMO_RELAY_VERSION   Release to install, for example 0.5.0 or v0.5.0.
                       Defaults to the latest stable release.
  GH_TOKEN            Optional GitHub token for the latest-release lookup.

Options:
  -InstallDir DIR      Destination directory (default: %LOCALAPPDATA%\nemo-relay\bin).
  -Help                Show this help text.

Examples:
  irm https://raw.githubusercontent.com/NVIDIA/NeMo-Relay/main/install.ps1 | iex
  $env:NEMO_RELAY_VERSION = '0.5.0'; irm https://raw.githubusercontent.com/NVIDIA/NeMo-Relay/main/install.ps1 | iex
  .\install.ps1 -InstallDir "$HOME\bin"
'@ | Write-Output
}

function Fail([string]$Message) {
    throw "nemo-relay installer: $Message"
}

function Get-ReleaseVersion {
    $version = $env:NEMO_RELAY_VERSION
    if ([string]::IsNullOrWhiteSpace($version)) {
        Write-Host 'Finding the latest stable NeMo Relay release...'
        try {
            $headers = @{
                Accept = 'application/vnd.github+json'
                'User-Agent' = 'nemo-relay-install-script'
            }
            if (-not [string]::IsNullOrWhiteSpace($env:GH_TOKEN)) {
                $headers.Authorization = "Bearer $env:GH_TOKEN"
            }
            $release = Invoke-RestMethod -Uri "$GitHubApiUrl/releases/latest" -Headers $headers -TimeoutSec 300
        }
        catch {
            $response = $_.Exception.Response
            if ($null -ne $response) {
                $status = [int]$response.StatusCode
                # PowerShell 5.1 uses WebHeaderCollection; PowerShell 7 uses HttpResponseHeaders.
                $remaining = $null
                $retryAfter = $null
                if ($response.Headers -is [System.Net.WebHeaderCollection]) {
                    $remaining = $response.Headers['X-RateLimit-Remaining']
                    $retryAfter = $response.Headers['Retry-After']
                }
                else {
                    if ($response.Headers.Contains('X-RateLimit-Remaining')) {
                        $remaining = @($response.Headers.GetValues('X-RateLimit-Remaining'))[0]
                    }
                    if ($response.Headers.Contains('Retry-After')) {
                        $retryAfter = @($response.Headers.GetValues('Retry-After'))[0]
                    }
                }
                if ($status -eq 429 -or ($status -eq 403 -and (
                    $remaining -eq '0' -or $null -ne $retryAfter -or
                    $_.ErrorDetails.Message -match 'rate limit'
                ))) {
                    Fail 'GitHub API rate limit reached; set NEMO_RELAY_VERSION to a release tag to skip the lookup, or set GH_TOKEN for authenticated requests'
                }
            }
            Fail 'could not resolve the latest stable release'
        }
        $version = $release.tag_name
        if ([string]::IsNullOrWhiteSpace($version)) {
            Fail 'latest release response did not contain a tag name'
        }
    }

    $version = $version -replace '^v', ''
    if ($version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(-(alpha|beta|rc)\.[0-9]+)?$') {
        Fail "unsupported version '$version'; expected 0.5.0 or a prerelease such as 0.5.0-rc.1"
    }
    return $version
}

function Get-Target {
    $architecture = $env:PROCESSOR_ARCHITEW6432
    if ([string]::IsNullOrWhiteSpace($architecture)) {
        $architecture = $env:PROCESSOR_ARCHITECTURE
    }
    if ([string]::IsNullOrWhiteSpace($architecture)) {
        Fail "unsupported Windows architecture '$architecture'. Supported platforms: Windows x86_64 and Windows ARM64. For other platforms, use 'cargo install nemo-relay-cli'."
    }

    switch ($architecture.ToUpperInvariant()) {
        'AMD64' { return 'x86_64-pc-windows-msvc' }
        'X86_64' { return 'x86_64-pc-windows-msvc' }
        'ARM64' { return 'aarch64-pc-windows-msvc' }
        default { Fail "unsupported Windows architecture '$architecture'. Supported platforms: Windows x86_64 and Windows ARM64. For other platforms, use 'cargo install nemo-relay-cli'." }
    }
}

function Download-File([string]$Uri, [string]$Path) {
    try {
        Invoke-WebRequest -Uri $Uri -OutFile $Path -UseBasicParsing -TimeoutSec 300
    }
    catch {
        Fail "could not download $Uri"
    }
}

function Remove-StaleRelayBackups([string]$Directory) {
    # Replace can leave the old image locked until its process exits. Retry on
    # every install, including backups left by older versions of this script.
    foreach ($backup in @(Get-ChildItem -LiteralPath $Directory -Force -File |
        Where-Object { $_.Name -match '^\.nemo-relay\.backup\.[0-9a-f]{32}$' })) {
        try {
            Remove-Item -LiteralPath $backup.FullName -Force -ErrorAction Stop
        }
        catch {
            Write-Warning "Could not remove Relay backup '$($backup.FullName)'; close processes using it and rerun install.ps1 or uninstall.ps1. $($_.Exception.Message)"
        }
    }
}

function Add-ToPath([string]$Value, [string]$Directory) {
    foreach ($entry in ($Value -split ';')) {
        if ($entry -and [string]::Equals($entry.Trim().TrimEnd('\'), $Directory, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $Value
        }
    }
    if ([string]::IsNullOrEmpty($Value)) {
        return $Directory
    }
    return "$Value;$Directory"
}

function Add-InstallDirectoryToPath([string]$Directory) {
    $directory = [System.IO.Path]::GetFullPath($Directory).TrimEnd('\')
    $userEnvironmentKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    if ($null -eq $userEnvironmentKey) {
        Fail 'could not open the Windows user environment registry key'
    }
    try {
        $userPath = $userEnvironmentKey.GetValue(
            'Path',
            $null,
            [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        )
        if ($null -eq $userPath) {
            $userPath = ''
            $userPathKind = [Microsoft.Win32.RegistryValueKind]::String
        }
        else {
            $userPath = [string]$userPath
            $userPathKind = $userEnvironmentKey.GetValueKind('Path')
        }

        $updatedUserPath = Add-ToPath $userPath $directory
        if ($updatedUserPath -ne $userPath) {
            $userEnvironmentKey.SetValue('Path', $updatedUserPath, $userPathKind)
        }
    }
    finally {
        $userEnvironmentKey.Dispose()
    }
    $env:Path = Add-ToPath $env:Path $directory
}

if ($Help) {
    Show-Usage
    exit 0
}

try {
    if ([string]::IsNullOrWhiteSpace($InstallDir)) {
        if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
            Fail 'LOCALAPPDATA must be set to choose the default install directory'
        }
        $InstallDir = Join-Path $env:LOCALAPPDATA 'nemo-relay\bin'
    }
    if ([string]::IsNullOrWhiteSpace($InstallDir)) {
        Fail 'install directory must not be empty'
    }

    $version = Get-ReleaseVersion
    $target = Get-Target
    $asset = "nemo-relay-cli-$target-$version.exe"
    $assetUrl = "$GitHubUrl/releases/download/$version/$asset"
    $checksumUrl = "$assetUrl.sha256"

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    if (-not (Test-Path -LiteralPath $InstallDir -PathType Container)) {
        Fail "install path is not a directory: $InstallDir"
    }
    $InstallDir = [System.IO.Path]::GetFullPath($InstallDir)
    $downloadFile = Join-Path $InstallDir ".nemo-relay.download.$([guid]::NewGuid().ToString('N'))"
    $checksumFile = Join-Path $InstallDir ".nemo-relay.checksum.$([guid]::NewGuid().ToString('N'))"
    $backupFile = Join-Path $InstallDir ".nemo-relay.backup.$([guid]::NewGuid().ToString('N'))"
    $destination = Join-Path $InstallDir 'nemo-relay.exe'

    try {
        Write-Output "Downloading NeMo Relay CLI $version for $target..."
        Download-File $assetUrl $downloadFile
        Download-File $checksumUrl $checksumFile

        $expectedChecksum = ((Get-Content -LiteralPath $checksumFile -TotalCount 1).Trim() -split '\s+')[0].ToLowerInvariant()
        if ($expectedChecksum -notmatch '^[0-9a-f]{64}$') {
            Fail "invalid checksum file for $asset"
        }
        $actualChecksum = (Get-FileHash -LiteralPath $downloadFile -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualChecksum -ne $expectedChecksum) {
            Fail "checksum verification failed for $asset"
        }

        if (Test-Path -LiteralPath $destination) {
            [System.IO.File]::Replace($downloadFile, $destination, $backupFile)
        }
        else {
            [System.IO.File]::Move($downloadFile, $destination)
        }
    }
    finally {
        Remove-Item -LiteralPath $downloadFile, $checksumFile -Force -ErrorAction SilentlyContinue
        Remove-StaleRelayBackups $InstallDir
    }

    Add-InstallDirectoryToPath $InstallDir
    Write-Output "Installed NeMo Relay CLI $version to $destination"
    Write-Output "Added $InstallDir to the Windows user PATH. Newly opened shells inherit this change."
}
catch {
    Write-Error $_
    exit 1
}
