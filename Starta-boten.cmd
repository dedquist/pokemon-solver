@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Pokemon Solver - Reg M-D CTS
where node.exe >nul 2>nul || goto requirements
where npm.cmd >nul 2>nul || goto requirements
set "BIN=%CD%\.runtime\node_modules\bun\bin\bun.exe"
set "CHAMPIONS_STRUCTURED_PYTHON=%CD%\.runtime\venv\Scripts\python.exe"
set "CHAMPIONS_STRUCTURED_RUN="
set "CHAMPIONS_USE_PLAYER=1"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if not exist ".runtime" mkdir ".runtime"
if not exist "%BIN%" call npm.cmd install --prefix .runtime --no-audit --no-fund --save-exact bun@1.4.4 || goto fail
if not exist "%CHAMPIONS_STRUCTURED_PYTHON%" (
  where py.exe >nul 2>nul
  if errorlevel 1 (
    python.exe -m venv .runtime\venv || goto requirements
  ) else (
    py.exe -3 -m venv .runtime\venv || goto requirements
  )
)
if not exist ".runtime\cpu-2.11.ok" (
  echo Installerar PyTorch CPU. Forsta starten kan ta flera minuter.
  "%CHAMPIONS_STRUCTURED_PYTHON%" -m pip install --only-binary=:all: numpy==2.4.4 || goto fail
  "%CHAMPIONS_STRUCTURED_PYTHON%" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 || goto fail
  "%CHAMPIONS_STRUCTURED_PYTHON%" -c "import torch, numpy" || goto fail
  echo ok>.runtime\cpu-2.11.ok
)
cd champions-coach || goto fail
if not exist "node_modules\pokemon-showdown\dist\sim\battle.js" (
  "%BIN%" install --frozen-lockfile --ignore-scripts || goto fail
  "%BIN%" run build:sim || goto fail
)
"%BIN%" run tools/prepare-player.ts || goto fail
cd ..\champions-showdown-local || goto fail
if /I "%~1"=="--setup" exit /b 0
echo Lat fonstret vara oppet. Avsluta med Ctrl+C.
"%BIN%" run server.ts --official-training --port 48731
if errorlevel 1 goto fail
exit /b 0
:requirements
echo Installera Node.js LTS med npm och Python 3.11-3.13 x64. Starta sedan igen.
:fail
echo Starten misslyckades. Kontrollera felmeddelandet ovan.
if /I not "%~1"=="--setup" pause
exit /b 1