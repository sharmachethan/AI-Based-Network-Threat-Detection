[CmdletBinding()]
param([switch]$CheckOnly, [switch]$NoBrowser, [switch]$Demo)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Missing $python. Follow docs/LOCAL_LAUNCH.md to create the environment."
}
$flags = @()
if ($CheckOnly) { $flags += '--check' }
if ($NoBrowser) { $flags += '--no-browser' }
if ($Demo) { $flags += '--demo' }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -m src.launch_threatdesk @flags
    if ($LASTEXITCODE -ne 0) { throw "Threat Desk stopped with exit code $LASTEXITCODE. See the output above." }
} finally {
    Pop-Location
}
