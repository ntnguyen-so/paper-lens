[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$directory = Join-Path $root "runtime\tools"
$archive = Join-Path $directory "copilot-win32-x64.zip"
$target = Join-Path $directory "cli-1.0.112"
$expected = "159a5e610c7b64c4b68b97a812fd7913182f372cb84ce688d81167d5277896d9"
New-Item -ItemType Directory -Force -Path $directory | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest `
        -Uri "https://github.com/github/copilot-cli/releases/download/v1.0.112/copilot-win32-x64.zip" `
        -OutFile $archive
}
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
    throw "Copilot CLI archive checksum mismatch. The archive was not extracted."
}
Expand-Archive -LiteralPath $archive -DestinationPath $target -Force
if (-not (Test-Path -LiteralPath (Join-Path $target "copilot.exe") -PathType Leaf)) {
    throw "Copilot CLI archive did not contain the expected executable."
}
Write-Host "Project-local CLI installed at $target. The global CLI was left unchanged."
