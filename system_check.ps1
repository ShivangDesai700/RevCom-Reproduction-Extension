

$ErrorActionPreference = "Continue"

Write-Host "`n==================================================" -ForegroundColor Cyan
Write-Host "        REVCOM - SYSTEM DIAGNOSTIC REPORT" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# --------------------------------------------------
# 1. Operating System
# --------------------------------------------------
Write-Host "`n[1] OPERATING SYSTEM" -ForegroundColor Yellow

Get-CimInstance Win32_OperatingSystem |
Select-Object Caption, Version, OSArchitecture

# --------------------------------------------------
# 2. CPU
# --------------------------------------------------
Write-Host "`n[2] PROCESSOR" -ForegroundColor Yellow

Get-CimInstance Win32_Processor |
Select-Object Name, NumberOfCores, NumberOfLogicalProcessors

# --------------------------------------------------
# 3. RAM
# --------------------------------------------------
Write-Host "`n[3] MEMORY (RAM)" -ForegroundColor Yellow

$os = Get-CimInstance Win32_OperatingSystem

$totalRAM = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$freeRAM  = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$usedRAM  = [math]::Round($totalRAM - $freeRAM, 2)

Write-Host "Total RAM      : $totalRAM GB"
Write-Host "Available RAM  : $freeRAM GB"
Write-Host "Currently Used  : $usedRAM GB"

# --------------------------------------------------
# 4. GPU
# --------------------------------------------------
Write-Host "`n[4] GRAPHICS / GPU" -ForegroundColor Yellow

$gpuList = Get-CimInstance Win32_VideoController

foreach ($gpu in $gpuList) {
    Write-Host "`nGPU Name       : $($gpu.Name)"
    Write-Host "Driver Version : $($gpu.DriverVersion)"

    if ($gpu.AdapterRAM) {
        $gpuRAM = [math]::Round($gpu.AdapterRAM / 1GB, 2)
        Write-Host "Reported VRAM : $gpuRAM GB"
    }
    else {
        Write-Host "Reported VRAM : Not available"
    }
}

# --------------------------------------------------
# 5. Disk Space
# --------------------------------------------------
Write-Host "`n[5] STORAGE" -ForegroundColor Yellow

$projectDrive = (Get-Location).Drive.Name

Get-Volume |
Where-Object { $_.DriveLetter } |
Select-Object DriveLetter, FileSystem,
    @{Name="FreeSpace_GB";Expression={[math]::Round($_.SizeRemaining / 1GB, 2)}},
    @{Name="TotalSize_GB";Expression={[math]::Round($_.Size / 1GB, 2)}}

Write-Host "`nProject Drive: $projectDrive"

# --------------------------------------------------
# 6. Python
# --------------------------------------------------
Write-Host "`n[6] PYTHON ENVIRONMENT" -ForegroundColor Yellow

if (Test-Path ".\.venv\Scripts\python.exe") {
    $pythonExe = ".\.venv\Scripts\python.exe"
    Write-Host "Using project virtual environment."
}
else {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue

    if ($pythonCmd) {
        $pythonExe = "python"
        Write-Host "Project .venv not found. Using system Python."
    }
    else {
        $pythonExe = $null
        Write-Host "Python is not installed or not in PATH." -ForegroundColor Red
    }
}

if ($pythonExe) {
    & $pythonExe --version

    & $pythonExe -c "import sys,platform; print('Executable:',sys.executable); print('Architecture:',platform.architecture()[0])"
}

# --------------------------------------------------
# 7. PyTorch / CUDA
# --------------------------------------------------
Write-Host "`n[7] PYTORCH / CUDA" -ForegroundColor Yellow

if ($pythonExe) {
    & $pythonExe -c "import torch; print('PyTorch Version:',torch.__version__); print('CUDA Available:',torch.cuda.is_available()); print('CUDA Version:',torch.version.cuda); print('GPU Count:',torch.cuda.device_count()); [print('GPU',i,':',torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]" 2>$null

    if ($LASTEXITCODE -ne 0) {
        Write-Host "PyTorch is not installed in the selected Python environment."
    }
}

# --------------------------------------------------
# 8. Project Environment
# --------------------------------------------------
Write-Host "`n[8] PROJECT ENVIRONMENT" -ForegroundColor Yellow

Write-Host "Project Path  : $(Get-Location)"
Write-Host "Virtual Env   : $(Test-Path '.\.venv\Scripts\python.exe')"
Write-Host "requirements  : $(Test-Path '.\requirements.txt')"
Write-Host "setup.ps1   : $(Test-Path '.\setup.ps1')"

Write-Host "`n==================================================" -ForegroundColor Green
Write-Host "          DIAGNOSTIC COMPLETED" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
