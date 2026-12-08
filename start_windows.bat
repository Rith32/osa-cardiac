@echo off
rem OSA-Cardiac: double-click to install (first time only) and open the app in your browser.
cd /d "%~dp0"

set PY=
where py >nul 2>nul && set "PY=py -3"
if "%PY%"=="" where python >nul 2>nul && set "PY=python"
if "%PY%"=="" (
  echo Python 3.11 or newer is needed. Download it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: installing OSA-Cardiac ^(about 5 minutes, needs internet^)...
  %PY% -m venv .venv || goto fail
  ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)

echo Starting OSA-Cardiac. It opens in your browser; keep this window open while you use it.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.headless false
pause
exit /b 0

:fail
echo Installation failed. See the messages above.
pause
exit /b 1
