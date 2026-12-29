<#
.SYNOPSIS
    Launch ThoughtCapture v0.2 from this repository's Python 3.12 virtual environment.

.DESCRIPTION
    Without parameters, starts the system tray application in the background with
    pythonw.exe (no console window). Use -Console to run it attached to the current
    console so diagnostic output is visible.

.EXAMPLE
    .\launch.ps1

.EXAMPLE
    .\launch.ps1 -Console
#>
[CmdletBinding()]
param(
    [switch]$Console
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvScripts = Join-Path $root ".venv\Scripts"
$python = if ($Console) {
    Join-Path $venvScripts "python.exe"
} else {
    Join-Path $venvScripts "pythonw.exe"
}

if (-not (Test-Path -LiteralPath $python)) {
    Write-Error ("Virtual environment not found at {0}. Create it with: py -3.12 -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt" -f $venvScripts)
    exit 1
}

if ($Console) {
    & $python -m thoughtcapture.tray
    exit $LASTEXITCODE
}

Start-Process -FilePath $python -ArgumentList @("-m", "thoughtcapture.tray") -WorkingDirectory $root
Write-Host "ThoughtCapture started in the background. Look for the tray icon (right-click it for Settings and Exit)."
