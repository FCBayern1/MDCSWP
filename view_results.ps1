# View Training Results
# Quick access to logs and model files

param(
    [string]$ExperimentName = ""
)

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Training Results Viewer                       " -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location -Path "$PSScriptRoot\PythonEnd\logs"

if ($ExperimentName -eq "") {
    Write-Host "Available experiments:" -ForegroundColor Yellow
    Get-ChildItem -Directory -Recurse -Depth 1 | Where-Object { $_.Name -notmatch "^\d{4}-\d{2}-\d{2}" } | ForEach-Object {
        Write-Host "  - $($_.FullName.Replace($PWD.Path + '\', ''))" -ForegroundColor Green
    }
    Write-Host ""
    Write-Host "Usage: .\view_results.ps1 -ExperimentName 'CSV_Train\Exp1_CSVSimple_Ent_0_01'" -ForegroundColor Cyan
    exit
}

$expPath = Join-Path $PWD $ExperimentName

if (-not (Test-Path $expPath)) {
    Write-Host "Experiment not found: $ExperimentName" -ForegroundColor Red
    exit 1
}

Write-Host "Experiment: $ExperimentName" -ForegroundColor Cyan
Write-Host "Location: $expPath" -ForegroundColor Gray
Write-Host ""

# Show files
Write-Host "Files in experiment directory:" -ForegroundColor Yellow
Get-ChildItem $expPath | Format-Table Name, Length, LastWriteTime

# Show last 10 lines of progress.csv if exists
$progressFile = Join-Path $expPath "progress.csv"
if (Test-Path $progressFile) {
    Write-Host ""
    Write-Host "Last 10 episodes (progress.csv):" -ForegroundColor Yellow
    Get-Content $progressFile | Select-Object -Last 11
}

# Check if best model exists
$modelFile = Join-Path $expPath "best_model.zip"
if (Test-Path $modelFile) {
    Write-Host ""
    Write-Host "✓ Best model available: best_model.zip" -ForegroundColor Green
    Write-Host "  Size: $((Get-Item $modelFile).Length / 1MB) MB"
}

Write-Host ""
Write-Host "To open directory in Explorer:" -ForegroundColor Cyan
Write-Host "  explorer '$expPath'" -ForegroundColor Gray
Write-Host ""
Write-Host "To start TensorBoard:" -ForegroundColor Cyan
Write-Host "  cd $PSScriptRoot\PythonEnd"
Write-Host "  tensorboard --logdir=logs" -ForegroundColor Gray
