# Start Python RL Training
# Run this AFTER the Java server is started

param(
    [string]$ExperimentId = "experiment_1"
)

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Starting RL Training - Experiment: $ExperimentId  " -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location -Path "$PSScriptRoot\PythonEnd"

# Check if virtual environment exists
if (-not (Test-Path ".venv\Scripts\Activate.ps1")) {
    Write-Host "Virtual environment not found. Creating..." -ForegroundColor Yellow
    python -m venv .venv

    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
} else {
    Write-Host "Activating virtual environment..." -ForegroundColor Green
    .\.venv\Scripts\Activate.ps1
}

Write-Host ""
Write-Host "Environment: $ExperimentId" -ForegroundColor Cyan
Write-Host "Starting training..." -ForegroundColor Yellow
Write-Host ""

$env:EXPERIMENT_ID = $ExperimentId
python mnt\utils\entrypoint.py

Write-Host ""
Write-Host "Training completed!" -ForegroundColor Green
