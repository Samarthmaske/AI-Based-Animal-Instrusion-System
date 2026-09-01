# setup_venv.ps1 - Create a virtual environment and install dependencies
# Usage: Open PowerShell in the project root and run as an elevated/normal user:
#   ./setup_venv.ps1

python -m venv .venv
# Activate the venv for the current PowerShell session
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "Virtual environment created and dependencies installed. Use '.\.venv\Scripts\Activate.ps1' to activate." -ForegroundColor Green
