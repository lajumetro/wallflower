@echo off
rem Membuka aplikasi wallflower (tab Kontrol Robot + Simulasi 3D).
cd /d "%~dp0"
title wallflower

set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo  Python is not installed on this computer.
    echo  1. Download it from https://www.python.org/downloads/
    echo  2. During setup, check "Add python.exe to PATH".
    echo  3. Double-click this file again.
    echo.
    pause
    exit /b 1
)

%PY% -c "import numpy, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo.
    echo  Installing numpy and matplotlib, once, internet required...
    echo.
    %PY% -m pip install --user numpy matplotlib
    if errorlevel 1 (
        echo.
        echo  Failed to install the libraries. Check the internet connection and try again.
        pause
        exit /b 1
    )
)

if /i "%~1"=="--cek" (
    echo  Ready: Python and libraries are installed.
    exit /b 0
)

where pyw >nul 2>nul && (start "" pyw "wallfollower_app.py" & exit /b 0)
where pythonw >nul 2>nul && (start "" pythonw "wallfollower_app.py" & exit /b 0)
%PY% "wallfollower_app.py"
if errorlevel 1 pause
