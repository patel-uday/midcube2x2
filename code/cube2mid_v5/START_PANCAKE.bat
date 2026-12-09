@echo off
rem midcube2x2: pancake control on this laptop's NVIDIA GPU (free, no Colab credits).
rem Double-click to start. Double-click again later to resume after any stop.
title midcube2x2 - pancake control on RTX 2050
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The Python setup in .venv is missing. Run START_SMALL_RUN.bat once first, then this file.
  pause
  exit /b
)
".venv\Scripts\python.exe" -c "import torch,sys; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND'); sys.exit(0 if ok else 1)" || goto :nogpu
echo.
echo === Pancake control: builds the 3.6M-state table (~1 min), then trains 30,000 steps. ===
echo === Leave this window open. Finished when it prints RUN COMPLETE. ===
echo === Results: ..\runs\control_pancake_seed0\ ===
echo.
".venv\Scripts\python.exe" -u run_experiment.py --preset control_pancake --base ..\runs
echo.
echo === Stopped. If it did not print RUN COMPLETE, double-click this file again to resume. ===
pause
exit /b

:nogpu
echo PyTorch cannot see the NVIDIA GPU. Update the NVIDIA driver, then run this file again.
pause
