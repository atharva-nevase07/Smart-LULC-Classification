@echo off
cd /d "%~dp0"
echo ============================================================
echo SMART LULC - Training Custom CNN and MobileNetV2 Models
echo ============================================================
python scripts\train_cnn.py
if errorlevel 1 goto :error
python scripts\train_mobilenet.py
if errorlevel 1 goto :error
python scripts\evaluate_models.py
if errorlevel 1 goto :error
echo.
echo All training and evaluation steps completed successfully!
pause
exit /b 0

:error
echo.
echo An error occurred during training or evaluation.
pause
exit /b 1
