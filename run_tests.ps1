# run_tests.ps1 - Run the project's pytest suite
# Usage: Open PowerShell in the project root and run:
#   ./run_tests.ps1

if (Test-Path ".\.venv\Scripts\python.exe") {
    .\.venv\Scripts\python.exe -m pytest -q
} else {
    python -m pytest -q
}
