# Start Java Gateway Server for RL Training
# Run this FIRST before starting Python training

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Starting Java Gateway Server for RL Training  " -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location -Path "$PSScriptRoot\JavaEnd"

Write-Host "Compiling Java project..." -ForegroundColor Yellow
mvn compile

if ($LASTEXITCODE -eq 0) {
    Write-Host "Compilation successful!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Starting server on port 25333..." -ForegroundColor Yellow
    Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
    Write-Host ""

    mvn exec:java "-Dexec.mainClass=com.mdcswp.josh.Main"
} else {
    Write-Host "Compilation failed! Please fix errors above." -ForegroundColor Red
    exit 1
}
