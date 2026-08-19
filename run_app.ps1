$pythonExe = "C:\Users\quincy1\Downloads\roop-cam\python\python.exe"
if (Test-Path $pythonExe) {
    & $pythonExe app.py
} else {
    python app.py
}
