# Start AnomalyVision RCA and open it in the browser.
#   Right-click > Run with PowerShell, or in a terminal:  .\run.ps1
param([int]$Port = 8000)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Python: project .venv if present, else the anomaly-vision venv the models were trained in.
$candidates = @("$PSScriptRoot\.venv\Scripts\python.exe", "$env:USERPROFILE\anomaly-vision\venv\Scripts\python.exe")
$python = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $python) { Write-Error "No Python environment found. See README.md > Setup."; exit 1 }

if (-not (Test-Path "$PSScriptRoot\data\anomaly.db")) {
    Write-Host "First run: building the historical defect database (about 3 minutes on GPU)..." -ForegroundColor Cyan
    & $python scripts\seed_history.py
}

Write-Host "Starting AnomalyVision RCA on http://localhost:$Port" -ForegroundColor Green
Start-Job -ScriptBlock { param($p) Start-Sleep 4; Start-Process "http://localhost:$p" } -ArgumentList $Port | Out-Null
& $python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port $Port
