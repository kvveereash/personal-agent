# Starts the native demo (see README.md). All the work is in run.py; extra options are passed on, e.g.:
#   .\deploy\native\start.ps1 --check-only
#   .\deploy\native\start.ps1 --provider ollama
$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot "..\..\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { Write-Error "No .venv here: create it and install the app first (README.md)." }
& $python (Join-Path $PSScriptRoot "run.py") start @args
exit $LASTEXITCODE
