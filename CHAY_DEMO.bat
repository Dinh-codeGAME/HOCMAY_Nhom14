@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto kiemtra
echo Lan dau chay: dang tao moi truong rieng, can co mang...
py -3.12 -m venv .venv >nul 2>nul
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto loi
:kiemtra
".venv\Scripts\python.exe" -c "import cv2, numpy, PIL, tkinter; cv2.CascadeClassifier" >nul 2>nul
if not errorlevel 1 goto chay
".venv\Scripts\python.exe" -m pip install numpy pillow "opencv-python<5"
if errorlevel 1 goto loi
:chay
".venv\Scripts\python.exe" demo_webcam.py
if errorlevel 1 goto loi
exit /b 0
:loi
echo.
echo CO LOI. Hay chup man hinh cua so nay.
pause
