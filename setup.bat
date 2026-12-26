@echo off
rem Launch the Jarvis setup wizard on Windows (double-click or run from cmd).
setlocal
set "DIR=%~dp0"
where py >nul 2>nul
if not errorlevel 1 goto use_py
where python >nul 2>nul
if not errorlevel 1 goto use_python
echo Python 3.9+ was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
exit /b 1

:use_py
py -3 "%DIR%setup_wizard.py" %*
exit /b %errorlevel%

:use_python
python "%DIR%setup_wizard.py" %*
exit /b %errorlevel%
