# run_app.ps1 - Start the Streamlit application
# Usage: Open PowerShell in the project root and run:
#   ./run_app.ps1

if (Test-Path ".\.venv\Scripts\python.exe") {
    .\.venv\Scripts\python.exe -m streamlit run app.py
} else {
    python -m streamlit run app.py
}
