@echo off
echo =======================================================
echo Starting AI Animal Intrusion Detection System
echo =======================================================

echo.
echo [1/2] Starting Streamlit Backend on port 8501...
start "Streamlit Backend" cmd /k ".\.venv\Scripts\python.exe -m streamlit run app.py"

echo [2/2] Starting Flutter Web Client on port 8080...
cd "cliend side flutter app"
start "Flutter Frontend" cmd /k "flutter run -d web-server --web-port 8080 --release"

echo.
echo Both applications have been launched in separate windows!
echo Backend: http://localhost:8501
echo Frontend: http://localhost:8080
echo.
pause
