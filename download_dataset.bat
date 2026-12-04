@echo off
cd /d "%~dp0"
echo ============================================================
echo SMART LULC - Downloading and Preparing EuroSAT RGB Dataset
echo ============================================================
python scripts\download_dataset.py
echo.
pause
