@echo off
REM Runs the full pipeline on Windows: data -> baseline -> Qwen benchmark.
REM Double-click this file, or run it from a terminal in the repo folder.
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [X] Python virtual environment not found. See README.md, section "Setup".
  pause
  exit /b 1
)
echo Using %PY%

if not exist "data\test.csv" (
  "%PY%" src\01_prepare_data.py || goto :error
)
"%PY%" src\02_baseline_tfidf.py || goto :error
"%PY%" src\03_qwen_zero_shot.py %* || goto :error

echo.
echo Done. Results are in the "results" folder.
pause
exit /b 0

:error
echo.
echo [X] A step failed: see the messages above.
pause
exit /b 1
