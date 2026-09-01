# AI-Based Animal Intrusion Detection & Alert System

This repository contains the Streamlit dashboard and supporting modules for an
AI-based animal intrusion detection and alert system using YOLO, OpenCV, Geopy,
and Twilio Voice.

## Quickstart (Windows / PowerShell)

1. Create and activate the virtual environment, then install dependencies:

```powershell
./setup_venv.ps1

# if you prefer manual steps:
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1
# python -m pip install -r requirements.txt
```

2. Run unit tests:

```powershell
./run_tests.ps1
```

3. Start the Streamlit app:

```powershell
./run_app.ps1
```

4. Open the app in your browser (Streamlit prints the local URL after starting).

## Usage Notes

- Configure Twilio credentials in `config.py` before enabling production alerts:
  - `TWILIO_ACCOUNT_SID`
  - `TWILIO_AUTH_TOKEN`
  - `TWILIO_FROM_NUMBER`
  - `TWILIO_TO_NUMBER`

- Use the sidebar `Enable Debug Mode` to skip real Twilio calls and inspect
  intermediate risk calculations.

- Upload a surveillance video using the sidebar and click `Start Processing Video`.

## Testing

Run tests with:

```powershell
python -m pytest -q
```

## Contact / Group

Group: G-28

## Deploying a Netlify-hosted Frontend (Recommended approach)

This project uses a Streamlit server and heavy ML dependencies, so it cannot run fully on Netlify.
Instead the repository includes a small static frontend that you can host on Netlify and a Docker-ready backend for real inference.

1. Frontend (Netlify)
  - The static demo frontend lives in the `frontend/` folder and is configured by `netlify.toml`.
  - The demo Netlify Function stub is in `netlify/functions/detect.py` and returns a fake detection JSON for UI testing.
  - To deploy the frontend to Netlify: create a new site, connect the repo, and set the build settings (default will publish the `frontend` folder).

2. Backend (model inference)
  - Deploy the full Streamlit app (or a FastAPI wrapper around the detection logic) to a container host that supports long-running Python services (Render, Fly.io, Cloud Run, Railway).
  - A `Dockerfile` is included at the project root that runs the existing Streamlit app. Build and push that image to your container registry and deploy to your chosen host.

3. Wiring frontend → backend
  - In the Netlify-hosted frontend, set the `Backend URL` input to the public endpoint of your deployed backend (e.g. `https://my-backend.example.com/process`).
  - The frontend will upload the video to that endpoint for real processing. Netlify Functions are only used for the demo stub.

Notes
- Running YOLO/PyTorch inside Netlify Functions is not supported due to size and runtime limits.
- If you want, I can add a small FastAPI endpoint that wraps the existing `AnimalDetector` and demonstrate how to deploy it as a Docker container; tell me which host you prefer and I'll scaffold it.
