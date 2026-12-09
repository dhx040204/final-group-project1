param([string]$Python = "python")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
& $Python -c "import sys,struct; assert sys.version_info[:2]==(3,14) and struct.calcsize('P')==8, 'Use CPython 3.14 x64 for this wheel'"
if ($LASTEXITCODE -ne 0) { throw "Python version check failed" }
& $Python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
$Interpreter = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
$Wheel = "https://download-r2.pytorch.org/whl/nightly/cu128/torch-2.12.0.dev20260408%2Bcu128-cp314-cp314-win_amd64.whl#sha256=8f603eac815ddaf0d0caf0a11a89613e52dd1f94f219df7c9430fb4a808e5fd3"
& $Interpreter -m pip install $Wheel
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
& $Interpreter -m pip install -r outputs/requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
& $Interpreter -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency check failed" }
& $Interpreter outputs/verify_baseline_dependencies.py
if ($LASTEXITCODE -ne 0) { throw "CUDA integration check failed" }
Write-Output "Environment installation and verification passed."
