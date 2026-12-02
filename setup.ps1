
$ErrorActionPreference = "Stop"

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host " RevCom Reproduction - Environment Setup" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# 1. Check Python
Write-Host "[1/6] Checking Python installation..." -ForegroundColor Yellow

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found. Install Python 3.10 (64-bit)."
}

$versionInfo = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"

if ($LASTEXITCODE -ne 0 -or $versionInfo -ne "3.10") {
    throw "Python 3.10 is required. Detected: $versionInfo"
}

python --version

# 2. Create virtual environment
Write-Host "`n[2/6] Creating virtual environment..." -ForegroundColor Yellow

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv

    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment creation failed."
    }

    Write-Host "Virtual environment created."
}
else {
    Write-Host "Existing virtual environment detected. Reusing it."
}

$venvPython = ".\.venv\Scripts\python.exe"

# 3. Upgrade pip
Write-Host "`n[3/6] Updating pip..." -ForegroundColor Yellow

& $venvPython -m pip install --upgrade pip

if ($LASTEXITCODE -ne 0) {
    throw "pip upgrade failed."
}

# 4. Install CPU PyTorch
Write-Host "`n[4/6] Installing PyTorch CPU..." -ForegroundColor Yellow

& $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu

if ($LASTEXITCODE -ne 0) {
    throw "PyTorch installation failed."
}

# 5. Install project dependencies
Write-Host "`n[5/6] Installing project dependencies..." -ForegroundColor Yellow

& $venvPython -m pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    throw "Project dependency installation failed."
}

# 6. Validate imports
Write-Host "`n[6/6] Verifying installed packages..." -ForegroundColor Yellow

& $venvPython -c "import numpy, pandas, sklearn, nltk, torch, sentence_transformers, pytest; print('All required imports succeeded.'); print('NumPy:', numpy.__version__); print('Pandas:', pandas.__version__); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Sentence Transformers:', sentence_transformers.__version__)"

if ($LASTEXITCODE -ne 0) {
    throw "Dependency verification failed."
}

Write-Host "`n========================================" -ForegroundColor Green
Write-Host " Setup completed successfully!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

Write-Host "`nActivate the environment using:" -ForegroundColor Cyan
Write-Host ".\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
