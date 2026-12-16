@echo off
setlocal
cd /d "%~dp0"
title Huss Tracker

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Sanal ortam olusturuluyor...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.12 kur,
        echo kurulumda "Add python.exe to PATH" kutusunu isaretle, sonra bu dosyayi tekrar ac.
        pause
        exit /b 1
    )
)

rem Paketleri ilk seferde ve requirements.txt degisince kur
fc /b requirements.txt ".venv\installed.txt" >nul 2>&1
if errorlevel 1 (
    echo [2/2] Paketler kuruluyor, birkac dakika surebilir...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Paketler kurulamadi. Internet baglantini kontrol edip tekrar dene.
        pause
        exit /b 1
    )
    copy /y requirements.txt ".venv\installed.txt" >nul
)

".venv\Scripts\python.exe" -u run.py %*
if errorlevel 1 pause
