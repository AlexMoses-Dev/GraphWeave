[CmdletBinding()]
param([string]$Output = "artifacts/smoke")
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot ".venv/Scripts/python.exe"
$previousCuda = $env:CUDA_VISIBLE_DEVICES
Push-Location $projectRoot
try {
    $env:CUDA_VISIBLE_DEVICES = "-1"
    # A fresh directory keeps repeated checks independent.
    $testTemp = Join-Path $projectRoot ("artifacts/test-runs/" + [guid]::NewGuid().ToString())
    New-Item -ItemType Directory -Force (Split-Path -Parent $testTemp) | Out-Null
    & $pythonPath -m pytest -q --basetemp $testTemp
    if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
    & $pythonPath -m graph_prototypes run --config configs/smoke.json --output $Output --device cpu
    if ($LASTEXITCODE -ne 0) { throw "CPU smoke experiment failed" }
} finally {
    $env:CUDA_VISIBLE_DEVICES = $previousCuda
    Pop-Location
}
