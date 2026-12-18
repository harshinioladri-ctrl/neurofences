@echo off
setlocal

python -m PyInstaller --noconfirm --clean --windowed --onedir --name NeuroFence --add-data "config.json;." --collect-all safetensors --collect-all reportlab --collect-all rich neurofence\desktop.py
if errorlevel 1 exit /b %errorlevel%

powershell -NoProfile -Command "Compress-Archive -Path 'dist\NeuroFence' -DestinationPath 'dist\NeuroFence-windows-x64.zip' -CompressionLevel Optimal -Force"
if errorlevel 1 exit /b %errorlevel%

echo Build created: dist\NeuroFence-windows-x64.zip
