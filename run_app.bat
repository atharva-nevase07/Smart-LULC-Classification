@echo off
cd /d "%~dp0"
echo ============================================================
echo SMART LULC - Launching Streamlit Dashboard
echo ============================================================
streamlit run app.py
pause
