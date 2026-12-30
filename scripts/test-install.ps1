# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

[CmdletBinding()]
param([switch]$ReleaseLookupOnly)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Installer = Join-Path $RepoRoot 'install.ps1'
$PowerShell = (Get-Process -Id $PID).Path
$TestRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("nemo-relay-install-test-" + [guid]::NewGuid().ToString('N'))
$InstallDir = Join-Path $TestRoot 'custom-bin'
$OriginalProcessPath = $env:Path
$OriginalVersion = $env:NEMO_RELAY_VERSION
$TestsRun = 0

function Fail([string]$Message) {
    throw "FAIL: $Message"
}

function Assert-True([bool]$Condition, [string]$Message) {
    if (-not $Condition) {
        Fail $Message
    }
}

function Assert-Contains([string]$Text, [string]$Expected) {
    Assert-True ($Text.Contains($Expected)) "expected '$Expected' in: $Text"
}

function Assert-PathContains([string]$PathValue, [string]$ExpectedDirectory) {
    $expected = [System.IO.Path]::GetFullPath($ExpectedDirectory).TrimEnd('\')
    foreach ($entry in ($PathValue -split ';')) {
        if ($entry -and [string]::Equals($entry.Trim().TrimEnd('\'), $expected, [System.StringComparison]::OrdinalIgnoreCase)) {
            return
        }
    }
    Fail "expected PATH to contain $expected"
}

function Assert-NoTemporaryFiles([string]$Directory) {
    if (Test-Path -LiteralPath $Directory) {
        $temporaryFiles = Get-ChildItem -LiteralPath $Directory -Filter '.nemo-relay.*' -Force
        Assert-True ($temporaryFiles.Count -eq 0) "temporary installer files were not cleaned up in $Directory"
    }
}

function Open-UserEnvironmentKey {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    if ($null -eq $key) {
        Fail 'could not open the Windows user environment registry key'
    }
    return $key
}

function Get-ExpectedTarget {
    $architecture = $env:PROCESSOR_ARCHITEW6432
    if ([string]::IsNullOrWhiteSpace($architecture)) {
        $architecture = $env:PROCESSOR_ARCHITECTURE
    }
    switch ($architecture.ToUpperInvariant()) {
        'AMD64' { return 'x86_64-pc-windows-msvc' }
        'X86_64' { return 'x86_64-pc-windows-msvc' }
        'ARM64' { return 'aarch64-pc-windows-msvc' }
        default { Fail "unexpected test architecture $architecture" }
    }
}

function Invoke-Installer {
    param(
        [string]$Directory,
        [switch]$CaptureProcessPath,
        [string[]]$Arguments = @()
    )

    if ($CaptureProcessPath) {
        $previousInstallerPath = $env:NEMO_RELAY_TEST_INSTALLER
        $previousInstallDir = $env:NEMO_RELAY_TEST_INSTALL_DIR
        $env:NEMO_RELAY_TEST_INSTALLER = $Installer
        $env:NEMO_RELAY_TEST_INSTALL_DIR = $Directory
        try {
            $command = '& $env:NEMO_RELAY_TEST_INSTALLER -InstallDir $env:NEMO_RELAY_TEST_INSTALL_DIR; Write-Output "__NEMO_RELAY_PATH__$env:Path"'
            $script:RunOutput = (& $PowerShell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command $command 2>&1 | Out-String)
        }
        finally {
            $env:NEMO_RELAY_TEST_INSTALLER = $previousInstallerPath
            $env:NEMO_RELAY_TEST_INSTALL_DIR = $previousInstallDir
        }
    }
    else {
        $script:RunOutput = (& $PowerShell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $Installer @Arguments 2>&1 | Out-String)
    }
    $script:RunStatus = $LASTEXITCODE
}

function Assert-Success {
    Assert-True ($RunStatus -eq 0) "expected success, got ${RunStatus}: $RunOutput"
}

function Assert-Failure {
    Assert-True ($RunStatus -ne 0) "expected failure: $RunOutput"
}

function Assert-ReleaseLookupResult {
    param($scenario, $message, $resolvedVersion)
    switch ($scenario) {
        { $_ -in @('success', 'authenticated') } {
            Assert-True ($message -eq '' -and $resolvedVersion -eq '1.0.0') "lookup failed: $message"
        }
        'pinned' {
            Assert-True ($message -eq '' -and $resolvedVersion -eq '1.0.0-rc.1') "pinned lookup failed: $message"
        }
        'malformed' {
            Assert-Contains $message 'latest release response did not contain a tag name'
        }
        { $_ -in @('primary', 'secondary', 'retry-after', 'too-many-requests') } {
            Assert-Contains $message 'GitHub API rate limit reached'
            Assert-Contains $message 'NEMO_RELAY_VERSION'
            Assert-Contains $message 'GH_TOKEN'
        }
        default {
            Assert-True ($message -eq 'nemo-relay installer: could not resolve the latest stable release') "unexpected error: $message"
        }
    }
}

function Test-ReleaseLookup {
    Add-Type -AssemblyName System.Net.Http
    # Load only the lookup and error functions, without running the installer or changing PATH.
    $tokens = $null
    $parseErrors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($Installer, [ref]$tokens, [ref]$parseErrors)
    Assert-True ($parseErrors.Count -eq 0) 'installer has syntax errors'
    foreach ($definition in $ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
        $node.Name -in @('Fail', 'Get-ReleaseVersion')
    }, $false)) {
        Invoke-Expression $definition.Extent.Text
    }
    $GitHubApiUrl = 'https://api.github.com/repos/NVIDIA/NeMo-Relay'
    $originalToken = $env:GH_TOKEN
    $originalLookupVersion = $env:NEMO_RELAY_VERSION
    # SONAR_IGNORE_START: a scoped test double must shadow the cmdlet called by the installer.
    function Invoke-RestMethod {
        # SONAR_IGNORE_END
        param($Uri, $Headers, $TimeoutSec)
        Assert-True ($Uri -eq "$GitHubApiUrl/releases/latest") 'unexpected API URL'
        Assert-True ($TimeoutSec -eq 300) 'missing API timeout'
        if ($scenario -eq 'pinned') { throw 'pinned version attempted an API lookup' }
        if ($env:GH_TOKEN) {
            Assert-True ($Headers.Authorization -eq "Bearer $env:GH_TOKEN") 'missing API authentication'
        }
        else {
            Assert-True (-not $Headers.ContainsKey('Authorization')) 'unexpected API authentication'
        }
        if ($scenario -in @('success', 'authenticated')) { return @{ tag_name = 'v1.0.0' } }
        if ($scenario -eq 'malformed') { return @{ not_tag_name = '1.0.0' } }
        $exception = New-Object System.Exception 'mock request failure'
        if ($scenario -ne 'transport') {
            $exception | Add-Member NoteProperty Response ([pscustomobject]@{ StatusCode = $status; Headers = $responseHeaders })
        }
        $record = New-Object System.Management.Automation.ErrorRecord $exception, 'MockApiError', 'InvalidOperation', $null
        $record.ErrorDetails = New-Object System.Management.Automation.ErrorDetails $body
        throw $record
    }
    try {
        foreach ($headerType in @('WindowsPowerShell', 'PowerShell7')) {
            foreach ($scenario in @('success', 'authenticated', 'pinned', 'primary', 'secondary', 'retry-after', 'too-many-requests', 'forbidden', 'unauthorized', 'not-found', 'server-error', 'transport', 'malformed')) {
                $script:TestsRun++
                $env:NEMO_RELAY_VERSION = ''
                $env:GH_TOKEN = ''
                $status = 403
                $body = '{"message":"Forbidden"}'
                if ($headerType -eq 'WindowsPowerShell') {
                    $responseHeaders = New-Object System.Net.WebHeaderCollection
                }
                else {
                    $responseHeaders = (New-Object System.Net.Http.HttpResponseMessage).Headers
                }
                switch ($scenario) {
                    'authenticated' { $env:GH_TOKEN = 'mock-secret-token' }
                    'pinned' { $env:NEMO_RELAY_VERSION = '1.0.0-rc.1' }
                    'primary' { $responseHeaders.Add('X-RateLimit-Remaining', '0') }
                    'secondary' { $body = '{"message":"You have exceeded a secondary rate limit."}' }
                    'retry-after' { $responseHeaders.Add('Retry-After', '60') }
                    'too-many-requests' { $status = 429 }
                    'unauthorized' { $status = 401 }
                    'not-found' { $status = 404 }
                    'server-error' { $status = 500 }
                }
                $message = ''
                try { $resolvedVersion = Get-ReleaseVersion }
                catch { $message = $_.Exception.Message }
                Assert-ReleaseLookupResult $scenario $message $resolvedVersion
            }
        }
    }
    finally {
        $env:GH_TOKEN = $originalToken
        $env:NEMO_RELAY_VERSION = $originalLookupVersion
    }
}

Test-ReleaseLookup
if ($ReleaseLookupOnly) {
    Write-Output "PASS: $TestsRun release lookup scenarios"
    exit 0
}

$UserEnvironmentKey = Open-UserEnvironmentKey
try {
    $OriginalUserPath = $UserEnvironmentKey.GetValue(
        'Path',
        $null,
        [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
    )
    $OriginalUserPathKind = if ($null -eq $OriginalUserPath) {
        $null
    }
    else {
        $UserEnvironmentKey.GetValueKind('Path')
    }
}
finally {
    $UserEnvironmentKey.Dispose()
}

try {
    New-Item -ItemType Directory -Force -Path $TestRoot | Out-Null

    $TestsRun++
    Invoke-Installer -Arguments @('-Help')
    Assert-Success
    Assert-Contains $RunOutput 'Usage:'

    $TestsRun++
    $env:NEMO_RELAY_VERSION = 'not-a-version'
    Invoke-Installer -Arguments @('-InstallDir', $InstallDir)
    Assert-Failure
    Assert-Contains $RunOutput 'unsupported version'

    $UserEnvironmentKey = Open-UserEnvironmentKey
    try {
        $UserEnvironmentKey.SetValue(
            'Path',
            '%USERPROFILE%\nemo-relay-installer-test',
            [Microsoft.Win32.RegistryValueKind]::ExpandString
        )
    }
    finally {
        $UserEnvironmentKey.Dispose()
    }

    $TestsRun++
    $env:NEMO_RELAY_VERSION = ''
    Invoke-Installer -Directory $InstallDir -CaptureProcessPath
    Assert-Success
    Assert-Contains $RunOutput ("for $(Get-ExpectedTarget)...")
    Assert-True (Test-Path -LiteralPath (Join-Path $InstallDir 'nemo-relay.exe') -PathType Leaf) 'latest install did not create nemo-relay.exe'
    $latestVersion = (& (Join-Path $InstallDir 'nemo-relay.exe') --version | Out-String)
    Assert-Contains $latestVersion 'nemo-relay '
    Assert-PathContains ([Environment]::GetEnvironmentVariable('Path', 'User')) $InstallDir
    $UserEnvironmentKey = Open-UserEnvironmentKey
    try {
        $RawUserPath = $UserEnvironmentKey.GetValue(
            'Path',
            $null,
            [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        )
        Assert-True ($UserEnvironmentKey.GetValueKind('Path') -eq [Microsoft.Win32.RegistryValueKind]::ExpandString) 'installer changed the user PATH registry value kind'
        Assert-Contains $RawUserPath '%USERPROFILE%\nemo-relay-installer-test'
    }
    finally {
        $UserEnvironmentKey.Dispose()
    }
    $processPath = ($RunOutput -split '__NEMO_RELAY_PATH__', 2)[1]
    Assert-True (-not [string]::IsNullOrWhiteSpace($processPath)) 'installer did not report its updated process PATH'
    Assert-PathContains $processPath $InstallDir
    Assert-NoTemporaryFiles $InstallDir

    # Historical backups are collected without touching lookalikes or directories.
    $staleBackup = Join-Path $InstallDir ('.nemo-relay.backup.' + [guid]::NewGuid().ToString('N'))
    $unrelatedBackup = Join-Path $InstallDir '.nemo-relay.backup.keep'
    $backupDirectory = Join-Path $InstallDir ('.nemo-relay.backup.' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType File -Path $staleBackup, $unrelatedBackup | Out-Null
    New-Item -ItemType Directory -Path $backupDirectory | Out-Null

    $TestsRun++
    $env:NEMO_RELAY_VERSION = '0.9.0'
    Invoke-Installer -Directory $InstallDir -CaptureProcessPath
    Assert-Success
    $pinnedVersion = (& (Join-Path $InstallDir 'nemo-relay.exe') --version | Out-String)
    Assert-Contains $pinnedVersion 'nemo-relay 0.9.0'
    Assert-True (-not (Test-Path -LiteralPath $staleBackup)) 'reinstall left a stale backup'
    Assert-True (Test-Path -LiteralPath $unrelatedBackup -PathType Leaf) 'reinstall removed an unrelated file'
    Assert-True (Test-Path -LiteralPath $backupDirectory -PathType Container) 'reinstall removed a backup-shaped directory'
    Remove-Item -LiteralPath $unrelatedBackup, $backupDirectory
    Assert-NoTemporaryFiles $InstallDir

    $TestsRun++
    $ActiveDir = Join-Path $TestRoot 'active-bin'
    New-Item -ItemType Directory -Path $ActiveDir | Out-Null
    $ActiveDestination = Join-Path $ActiveDir 'nemo-relay.exe'
    Copy-Item -LiteralPath $env:ComSpec -Destination $ActiveDestination
    $ActiveStartInfo = [System.Diagnostics.ProcessStartInfo]::new($ActiveDestination)
    $ActiveStartInfo.Arguments = '/d /q /k rem'
    $ActiveStartInfo.UseShellExecute = $false
    $ActiveStartInfo.RedirectStandardInput = $true
    $ActiveProcess = [System.Diagnostics.Process]::Start($ActiveStartInfo)
    try {
        Assert-True (-not $ActiveProcess.HasExited) 'test executable exited before reinstall'
        Invoke-Installer -Arguments @('-InstallDir', $ActiveDir)
        Assert-Success
        Assert-True (-not $ActiveProcess.HasExited) 'reinstall stopped the running executable'
        Assert-Contains $RunOutput 'Could not remove Relay backup'
        $backups = @(Get-ChildItem -LiteralPath $ActiveDir -Force -File -Filter '.nemo-relay.backup.*')
        Assert-True ($backups.Count -eq 1) 'in-use reinstall did not retain exactly one backup'
        Assert-Contains (& $ActiveDestination --version | Out-String) 'nemo-relay 0.9.0'
    }
    finally {
        if (-not $ActiveProcess.HasExited) {
            & taskkill.exe /PID $ActiveProcess.Id /T /F | Out-Null
            $ActiveProcess.WaitForExit()
        }
    }
    $TestsRun++
    Invoke-Installer -Arguments @('-InstallDir', $ActiveDir)
    Assert-Success
    Assert-NoTemporaryFiles $ActiveDir

    $TestsRun++
    $env:NEMO_RELAY_VERSION = '999.999.999'
    Invoke-Installer -Arguments @('-InstallDir', $InstallDir)
    Assert-Failure
    Assert-Contains $RunOutput 'could not download'
    Assert-Contains $RunOutput '999.999.999'
    $preservedVersion = (& (Join-Path $InstallDir 'nemo-relay.exe') --version | Out-String)
    Assert-Contains $preservedVersion 'nemo-relay 0.9.0'
    Assert-NoTemporaryFiles $InstallDir

    Write-Output "PASS: $TestsRun PowerShell installer scenarios"
}
finally {
    $UserEnvironmentKey = Open-UserEnvironmentKey
    try {
        if ($null -eq $OriginalUserPath) {
            $UserEnvironmentKey.DeleteValue('Path', $false)
        }
        else {
            $UserEnvironmentKey.SetValue('Path', $OriginalUserPath, $OriginalUserPathKind)
        }
    }
    finally {
        $UserEnvironmentKey.Dispose()
    }
    $env:Path = $OriginalProcessPath
    $env:NEMO_RELAY_VERSION = $OriginalVersion
    Remove-Item -LiteralPath $TestRoot -Recurse -Force -ErrorAction SilentlyContinue
}
