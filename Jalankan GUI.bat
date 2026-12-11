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
    echo  Python belum terpasang di komputer ini.
    echo  1. Unduh di https://www.python.org/downloads/
    echo  2. Saat memasang, centang "Add python.exe to PATH".
    echo  3. Klik dua kali file ini lagi.
    echo.
    pause
    exit /b 1
)

%PY% -c "import numpy, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo.
    echo  Memasang library numpy dan matplotlib, sekali saja, butuh internet...
    echo.
    %PY% -m pip install --user numpy matplotlib
    if errorlevel 1 (
        echo.
        echo  Gagal memasang library. Cek koneksi internet lalu coba lagi.
        pause
        exit /b 1
    )
)

if /i "%~1"=="--cek" (
    echo  Siap: Python dan library lengkap.
    exit /b 0
)

where pyw >nul 2>nul && (start "" pyw "wallfollower_app.py" & exit /b 0)
where pythonw >nul 2>nul && (start "" pythonw "wallfollower_app.py" & exit /b 0)
%PY% "wallfollower_app.py"
if errorlevel 1 pause
