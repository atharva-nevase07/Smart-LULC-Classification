@echo off
cd /d "%~dp0"
echo ============================================================
echo SMART LULC - Installing Required Python Dependencies
echo ============================================================
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Running environment check...
python scripts\check_environment.py
echo.
pause
