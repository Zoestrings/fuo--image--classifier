@echo off
set "PYTHON_EXE=C:\Users\quincy1\Downloads\roop-cam\python\python.exe"
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" train_model.py %*
) else (
    python train_model.py %*
)
pause
