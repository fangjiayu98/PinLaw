@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if defined VIRTUAL_ENV goto usepython
if defined CONDA_PREFIX goto usepython
py -3.11 -c "import sys" >nul 2>&1
if errorlevel 1 goto usepython
py -3.11 -B -u reproduce.py %*
goto done
:usepython
python -B -u reproduce.py %*
:done
set "rc=%ERRORLEVEL%"
if not "%rc%"=="0" echo PinLaw stopped with exit code %rc%. Check the message above.
popd
if "%~1"=="" if not defined PINLAW_NO_PAUSE pause
exit /b %rc%
