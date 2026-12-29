@echo off
rem Usage: run check | smoke | train [options] | test [options]
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment not found: %PY%
  echo See "Setup" in README.md
  exit /b 1
)
set "PYTHONIOENCODING=utf-8"
set "MODE=%~1"
set "ARGS="
:collect
shift
if "%~1"=="" goto dispatch
set ARGS=%ARGS% %1
goto collect
:dispatch
if "%MODE%"=="check" goto check
if "%MODE%"=="smoke" goto smoke
if "%MODE%"=="train" goto train
if "%MODE%"=="test" goto test
echo Usage:
echo   run check            leakage and correctness tests
echo   run smoke            one tiny run plus its evaluation, 2 epochs, numbers are meaningless
echo   run train            main result: arm U, inductive, 405 runs; resumes if interrupted
echo   run train --jobs 4     same, 4 processes in parallel
echo   run train --arms U S --modes inductive transductive     everything, 2430 runs
echo   run test             metrics from the saved predictions
exit /b 1

:check
"%PY%" -m pytest -q -p no:cacheprovider test_seed4.py
exit /b %errorlevel%

:smoke
"%PY%" main_modalFusion.py --smoke --sessions 1 --targets 1 2 --folds A --seeds 0 --jobs 2 || exit /b 1
"%PY%" evaluate_seed4.py --exp csmm_seed4_smoke --n-boot 100
exit /b %errorlevel%

:train
"%PY%" main_modalFusion.py %ARGS%
exit /b %errorlevel%

:test
"%PY%" evaluate_seed4.py %ARGS%
exit /b %errorlevel%
