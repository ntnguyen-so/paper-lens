[CmdletBinding()]
param([switch]$Browser)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Check {
    param([string]$Name, [string]$Executable, [string[]]$Arguments)
    Write-Host "`n$Name"
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)." }
}

Push-Location $root
try {
    Invoke-Check "Lint" "uv" @("run", "--no-sync", "ruff", "check", ".")
    Invoke-Check "Formatting" "uv" @("run", "--no-sync", "ruff", "format", "--check", ".")
    Invoke-Check "Types" "uv" @("run", "--no-sync", "mypy", "src")
    Invoke-Check "Offline regression" "uv" @("run", "--no-sync", "pytest", "-m", "not live", "-q")
    if ($Browser) {
        Invoke-Check "Browser fixtures" "npm" @("run", "test:browser")
    }
} finally {
    Pop-Location
}
