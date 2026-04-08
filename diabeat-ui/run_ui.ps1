$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
$venvPython = Join-Path $projectRoot ".venv313\Scripts\python.exe"

if (Test-Path $venvPython) {
    & $venvPython -m uvicorn diabeat_ui.api:app --app-dir $scriptDir --reload
}
else {
    py -m uvicorn diabeat_ui.api:app --app-dir $scriptDir --reload
}
