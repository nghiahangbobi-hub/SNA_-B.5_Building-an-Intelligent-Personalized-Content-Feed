@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set "PY="
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY (
  py -3 -c "import numpy" >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  python -c "import numpy" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Lan dau chay: dang cai numpy vao thu muc venv, can co mang...
  py -3 -m venv venv 2>nul || python -m venv venv
  if not exist "venv\Scripts\python.exe" (
    echo Khong tim thay Python. Hay cai Python 3.11 tro len tu python.org roi chay lai.
    pause
    exit /b 1
  )
  venv\Scripts\python.exe -m pip install --quiet "numpy>=2.1,<3"
  if errorlevel 1 (
    rmdir /s /q venv
    echo Cai thu vien khong thanh cong. Kiem tra mang roi chay lai.
    pause
    exit /b 1
  )
  set "PY=venv\Scripts\python.exe"
)
%PY% -m src.demo.server --bundle bundle
if errorlevel 1 pause
