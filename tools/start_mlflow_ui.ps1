$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$mlrunsPath = Join-Path $root "mlruns"
if (-not (Test-Path $mlrunsPath)) {
    New-Item -Path $mlrunsPath -ItemType Directory | Out-Null
}

Write-Host "Starting MLflow UI on http://127.0.0.1:5000"
Write-Host "Tracking URI: file:./mlruns"
Write-Host "Press Ctrl+C to stop."

$mlflowCandidates = @(
    ".\.venv\Scripts\mlflow.exe",
    ".\.venv313\Scripts\mlflow.exe"
)

foreach ($candidate in $mlflowCandidates) {
    if (Test-Path $candidate) {
        & $candidate ui --backend-store-uri ".\mlruns" --port 5000
        exit $LASTEXITCODE
    }
}

throw "Aucun executable MLflow trouve dans .venv ou .venv313."
