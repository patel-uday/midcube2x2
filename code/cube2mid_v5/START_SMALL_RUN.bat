@echo off
rem midcube2x2: small model (frontier8_small) on this laptop's NVIDIA GPU.
rem Double-click to start. Double-click again later to resume after any stop.
title midcube2x2 - small model on RTX 2050
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :run

echo === First-time setup (about 10 minutes, ~3 GB download) ===
set "PY="
where py >nul 2>nul && (py -3.12 --version >nul 2>nul && set "PY=py -3.12")
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY (
  echo Python 3.12 not found - installing it with winget ...
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
%PY% -m venv .venv || goto :fail
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu124 || goto :fail
".venv\Scripts\python.exe" -m pip install numpy || goto :fail

:run
".venv\Scripts\python.exe" -c "import torch,sys; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND'); sys.exit(0 if ok else 1)" || goto :nogpu
echo.
echo === Training the small model. Leave this window open. ===
echo === Results: ..\runs\frontier8_small_seed0\  (finished when it prints RUN COMPLETE) ===
echo.
".venv\Scripts\python.exe" run_experiment.py --preset frontier8_small --base ..\runs --grad-accum 4
echo.
echo === Stopped. If it did not print RUN COMPLETE, double-click this file again to resume. ===
pause
exit /b

:nogpu
echo PyTorch cannot see the NVIDIA GPU. Update the NVIDIA driver, then run this file again.
pause
exit /b

:fail
echo Setup failed - send Claude a photo or copy of the text above.
pause
