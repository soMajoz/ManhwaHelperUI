# Переустановка PaddlePaddle + PaddleOCR в .venv (если импорт libpaddle падает)
# Запуск из корня проекта: .\scripts\reinstall_paddle.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "No .venv found. Create: python -m venv .venv"
    exit 1
}
Set-Location $root

Write-Host "=== Uninstall paddle* ===" -ForegroundColor Cyan
& $py -m pip uninstall -y paddlepaddle-gpu paddlepaddle paddleocr paddlex 2>$null
& $py -m pip list | Select-String -Pattern "paddle"

Write-Host "`n=== Install paddlepaddle-gpu (PyPI) ===" -ForegroundColor Cyan
& $py -m pip install paddlepaddle-gpu

Write-Host "`n=== Install paddleocr ===" -ForegroundColor Cyan
& $py -m pip install "paddleocr>=2.7.0"

Write-Host "`n=== Check import ===" -ForegroundColor Cyan
& $py -c "from paddleocr import PaddleOCR; import paddle; print('OK:', paddle.__version__)"
