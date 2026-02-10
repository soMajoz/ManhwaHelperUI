# Установка зависимостей в .venv (порядок важен: сначала капризные библиотеки)
# Запуск: из корня проекта: .\scripts\install_venv.ps1
# Требуется: Python 3.10 в .venv, NVIDIA GPU для GPU-версий

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not (Test-Path "$root\.venv\Scripts\python.exe")) {
    Write-Host "Create .venv first: python -m venv .venv"
    exit 1
}
$py = "$root\.venv\Scripts\python.exe"
Set-Location $root

Write-Host "=== 1. Upgrade pip ===" -ForegroundColor Cyan
& $py -m pip install --upgrade pip

Write-Host "`n=== 2. PaddlePaddle GPU (капризная, первой) ===" -ForegroundColor Cyan
& $py -m pip install paddlepaddle-gpu

Write-Host "`n=== 3. PaddleOCR ===" -ForegroundColor Cyan
& $py -m pip install "paddleocr>=2.7.0"

Write-Host "`n=== 4. PyTorch CUDA 12.1 ===" -ForegroundColor Cyan
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

Write-Host "`n=== 5. Ultralytics + SAHI ===" -ForegroundColor Cyan
& $py -m pip install "ultralytics>=8.0.0" "sahi>=0.11.0"

Write-Host "`n=== 6. Остальное (PyQt6, pywin32, easyocr, python-dotenv) ===" -ForegroundColor Cyan
& $py -m pip install PyQt6 pywin32 easyocr python-dotenv

Write-Host "`n=== 7. Инфо о железе и библиотеках ===" -ForegroundColor Cyan
& $py scripts\hw_info.py

Write-Host "`nDone." -ForegroundColor Green
