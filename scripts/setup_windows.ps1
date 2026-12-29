# Preparacion automatica de Releste en Windows 10/11 (AMD RX 6600 DirectML / CUDA / CPU)
# Uso en PowerShell:
#   .\scripts\setup_windows.ps1                     # DirectML (recomendado para AMD RX 6600)
#   .\scripts\setup_windows.ps1 -Backend directml   # DirectML (DirectX 12, cualquier AMD/Intel/NVIDIA)
#   .\scripts\setup_windows.ps1 -Backend cuda       # NVIDIA CUDA
#   .\scripts\setup_windows.ps1 -Backend cpu        # Solo CPU
param(
    [ValidateSet("directml", "cuda", "cpu")]
    [string]$Backend = "directml"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host " Releste Windows Setup - Backend: $Backend" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 1. Instalar uv si no existe
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Instalando uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

# 2. Crear .venv (DirectML requiere Python 3.10 para compatibilidad oficial con torch-directml)
$PyVer = if ($Backend -eq "directml") { "3.10" } else { "3.12" }
Write-Host "[2/5] Creando .venv con Python $PyVer..."
uv venv .venv --python $PyVer

# 3. Instalar PyTorch segun backend
Write-Host "[3/5] Instalando PyTorch ($Backend)..."
switch ($Backend) {
    "directml" {
        uv pip install --python .venv\Scripts\python.exe torch-directml
    }
    "cuda" {
        uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
    }
    "cpu" {
        uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
    }
}

# 4. Instalar Releste y dependencias
Write-Host "[4/5] Instalando Releste..."
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# 5. Descargar Celeste PICO-8 y compilar libreleste.dll
Write-Host "[5/5] Descargando assets y compilando libreleste.dll..."
.venv\Scripts\python.exe scripts\setup_assets.py
.venv\Scripts\python.exe scripts\build_engine.py

Write-Host "`nVerificando hardware:" -ForegroundColor Green
.venv\Scripts\releste-info.exe
Write-Host "`nListo. Lanza entrenamiento con .\scripts\train.ps1 o el visor con .\scripts\ui.ps1" -ForegroundColor Green
