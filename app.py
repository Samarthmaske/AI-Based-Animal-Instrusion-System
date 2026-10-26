import sys
import os
import time
import tempfile
from pathlib import Path

# Silence harmless OpenCV FFmpeg TLS socket disconnect and reconnect messages
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "analyzeduration;1000000|probesize;1000000|reconnect;1|reconnect_streamed;1|reconnect_delay_max;2|http_persistent;0"

# Stabilize OpenBLAS/OMP memory allocation in multi-threaded Windows environments
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Silence harmless Windows asyncio ConnectionResetError (WinError 10054) on browser reload/disconnect
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass
    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport
        _orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost
        def _silent_call_connection_lost(self, exc):
            try:
                _orig_call_connection_lost(self, exc)
            except (ConnectionResetError, OSError):
                pass
        _ProactorBasePipeTransport._call_connection_lost = _silent_call_connection_lost
    except Exception:
        pass

import cv2
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

import streamlit as st

import numpy as np
import urllib.request

from config import CAMERA_LOCATIONS
from src.alerts import AlertManager
from src.database import (
    delete_all_detections,
    get_all_detections,
    get_detection_stats,
    init_db,
    log_detection,
    log_detection_async,
    register_user,
    get_all_users,
    update_user,
)
import importlib
import src.detector
try:
    importlib.reload(src.detector)
except Exception:
    pass
from src.detector import AnimalDetector, AsyncAnimalDetector
from src.risk_engine import calculate_distance, evaluate_risk
from src.train import train_yolov8
from src.phone_stream import PhoneCameraManager, FastLiveCapture
from src.video_player_overlay import draw_player_overlay, generate_standby_frame
import threading


def normalize_stream_url(raw_url: str) -> str:
    """Auto-correct common IP camera stream URLs (e.g. adding /video endpoint)."""
    url = str(raw_url).strip()
    if not url or url.isdigit():
        return url
    if os.path.exists(url) or (len(url) > 2 and url[1] == ":" and url[2] in ("\\", "/")):
        return url
    if not (url.startswith("http://") or url.startswith("https://") or url.startswith("rtsp://")):
        url = "http://" + url
    # Android IP Webcam app endpoint normalization
    if ":8080" in url and not any(url.endswith(ep) for ep in ["/video", "/videofeed", "/shot.jpg"]):
        url = url.rstrip("/") + "/video"
    # DroidCam endpoint normalization
    if ":4747" in url and not any(url.endswith(ep) for ep in ["/video", "/mjpegfeed"]):
        url = url.rstrip("/") + "/video"
    return url


def fetch_http_frame(url: str):
    """Fallback frame grabber for HTTP snapshot endpoints like /shot.jpg."""
    try:
        req = urllib.request.urlopen(url, timeout=1.5)
        arr = np.frombuffer(req.read(), dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def prepare_youtube_source(raw_url: str):
    """Prepare a YouTube video for 100% butter-smooth, uninterrupted surveillance playback.

    If the video is a recorded YouTube video (VOD), downloads/caches the fast 480p/360p video
    stream locally in ~2 seconds so OpenCV reads it directly from disk with ZERO network buffering,
    ZERO CDN rate-limiting, exact frame count, and continuous fluid 30 FPS playback.
    If it is a 24/7 live broadcast, returns the direct HLS stream URL with is_live=True.

    Returns:
        (video_path_or_url, is_live, title)
    """
    import yt_dlp
    from pathlib import Path

    url = raw_url.strip()
    if not url.startswith(("http://", "https://")):
        url = f"https://www.youtube.com/watch?v={url}"

    cache_dir = Path(tempfile.gettempdir()) / "wildlife_yt_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    probe_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "socket_timeout": 10,
    }
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise ValueError("Could not extract info from YouTube URL.")

    is_live = bool(info.get("is_live") or info.get("live_status") == "is_live")
    video_id = info.get("id", "yt_video")
    title = info.get("title", "YouTube Video")

    if is_live:
        stream_url = info.get("url")
        if not stream_url:
            formats = [f for f in info.get("formats", []) if f.get("url")]
            if formats:
                stream_url = formats[-1]["url"]
        return stream_url or url, True, title

    # Recorded YouTube video: Check local disk cache first (instant 0.0s load)
    cached_candidates = list(cache_dir.glob(f"{video_id}.*"))
    for c in cached_candidates:
        if c.stat().st_size > 100000:
            return str(c), False, title

    # Fast download of 480p/360p video-only stream (typically completes in 2-3s)
    out_template = str(cache_dir / f"{video_id}.%(ext)s")
    dl_opts = {
        "format": "bestvideo[height<=480]/bestvideo[height<=720]/best[height<=480]/best",
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 15,
    }
    with yt_dlp.YoutubeDL(dl_opts) as ydl:
        dl_info = ydl.extract_info(url, download=True)
        final_path = ydl.prepare_filename(dl_info)

    return final_path, False, title


@st.cache_data(ttl=3600, show_spinner=False)
def extract_youtube_stream_url(raw_url: str) -> str:
    """Extract direct stream URL or cached path for YouTube stream."""
    path, _, _ = prepare_youtube_source(raw_url)
    return path


DEFAULT_ACTIVE_MODEL = (
    "models/animals80_best.pt"
    if os.path.exists("models/animals80_best.pt")
    else ("runs/detect/runs/tiger_detector/weights/best.pt, yolov8n.pt" if os.path.exists("runs/detect/runs/tiger_detector/weights/best.pt") else "yolov8n.pt")
)


@st.cache_resource
def load_animal_detector(model_path: str = DEFAULT_ACTIVE_MODEL):
    return AnimalDetector(model_path=model_path)


st.set_page_config(page_title="AI Animal Intrusion Detection", layout="wide", page_icon="🐾")

st.markdown("""
<style>
/* Modern Glassmorphic Dark UI Theme */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Big Center Start Surveillance Button */
button[key="center_main_start_btn"],
div.center-start-btn button {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
    color: #ffffff !important;
    font-size: 19px !important;
    font-weight: 800 !important;
    padding: 14px 32px !important;
    border-radius: 12px !important;
    border: 1px solid #34d399 !important;
    box-shadow: 0 6px 24px rgba(16, 185, 129, 0.45) !important;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    transition: all 0.25s ease-in-out !important;
}

button[key="center_main_start_btn"]:hover,
div.center-start-btn button:hover {
    transform: translateY(-2px) scale(1.02);
    box-shadow: 0 10px 30px rgba(16, 185, 129, 0.65) !important;
}

/* Stop button */
button[key="center_main_stop_btn"],
div.center-stop-btn button {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
    color: #ffffff !important;
    font-size: 19px !important;
    font-weight: 800 !important;
    padding: 14px 32px !important;
    border-radius: 12px !important;
    border: 1px solid #f87171 !important;
    box-shadow: 0 6px 24px rgba(239, 68, 68, 0.45) !important;
    letter-spacing: 0.6px;
    transition: all 0.25s ease-in-out !important;
}

button[key="center_main_stop_btn"]:hover,
div.center-stop-btn button:hover {
    transform: translateY(-2px) scale(1.02);
    box-shadow: 0 10px 30px rgba(239, 68, 68, 0.65) !important;
}

/* YouTube Style Video Card below player */
.yt-player-card {
    background: rgba(18, 24, 38, 0.85);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 10px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}

.yt-title {
    font-size: 18px;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.yt-meta-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    color: #94a3b8;
    font-size: 13px;
    margin-top: 6px;
}

.yt-badge {
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.3);
    color: #60a5fa;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
}

.yt-badge-live {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: #f87171;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
}

.yt-badge-safe {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #34d399;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background: rgba(22, 28, 44, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 12px 18px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
}
</style>
""", unsafe_allow_html=True)
init_db()
phone_mgr = PhoneCameraManager.get_instance(8088)

st.sidebar.header("System Controls")
if st.sidebar.button("🔄 Clear Cache & Reload App", width="stretch"):
    st.cache_resource.clear()
    st.session_state.clear()
    import importlib
    import config
    import src.alerts
    importlib.reload(config)
    importlib.reload(src.alerts)
    st.session_state["alert_manager"] = src.alerts.AlertManager()
    st.rerun()

if "animal_detector" not in st.session_state:
    st.session_state["animal_detector"] = load_animal_detector()

if "alert_manager" not in st.session_state:
    st.session_state["alert_manager"] = AlertManager()

if "alert_cooldown_map" not in st.session_state:
    st.session_state["alert_cooldown_map"] = {}

if "video_process_allowed" not in st.session_state:
    st.session_state["video_process_allowed"] = False

if "current_source_id" not in st.session_state:
    st.session_state["current_source_id"] = None

if "video_logged_animals" not in st.session_state:
    st.session_state["video_logged_animals"] = []

if "last_alert_html" not in st.session_state:
    st.session_state["last_alert_html"] = ""

st.sidebar.header("Video Source & Camera")
source_type = st.sidebar.radio(
    "Select Video Source",
    ["Upload Video", "YouTube Stream", "Webcam / IP Camera", "📱 Phone Camera (Wireless / Online)"]
)

video_file = None
youtube_url = ""
camera_stream = ""
phone_method = "browser"
phone_stream_url = ""
device_cam_idx = 0

camera_names = [f"{camera['name']} ({camera['latitude']}, {camera['longitude']})" for camera in CAMERA_LOCATIONS]

if source_type == "Upload Video":
    upload_source_mode = st.sidebar.radio(
        "Upload Section Input Mode",
        ["📁 Upload Video File (.mp4, .avi)", "📷 Device Camera (Built-in / USB Webcam)"],
        index=0 if st.session_state.get("upload_source_mode_val", "file") == "file" else 1,
        help="Upload a video file from your computer or run live surveillance using your device's camera."
    )
    if "Device" in upload_source_mode:
        st.session_state["upload_source_mode_val"] = "camera"
        device_cam_idx = st.sidebar.selectbox(
            "Select Device Camera Device",
            options=[0, 1, 2],
            format_func=lambda x: f"Camera {x} (Default Built-in / Webcam)" if x == 0 else f"Camera {x} (External USB Camera)",
            help="Index 0 is the default built-in camera/webcam on your device."
        )
        st.sidebar.caption("📹 Live real-time surveillance directly from your device's camera.")
    else:
        st.session_state["upload_source_mode_val"] = "file"
        video_file = st.sidebar.file_uploader("Upload Surveillance Video", type=["mp4", "avi", "mov", "mkv"])
        device_cam_idx = 0

    selected_camera_idx = st.sidebar.selectbox(
        "Camera Location Preset",
        list(range(len(CAMERA_LOCATIONS))),
        format_func=lambda i: camera_names[i],
    )
    selected_camera = CAMERA_LOCATIONS[selected_camera_idx]

elif source_type == "YouTube Stream":
    youtube_url = st.sidebar.text_input("YouTube Video/Live URL")
    selected_camera_idx = st.sidebar.selectbox(
        "Camera Location Preset",
        list(range(len(CAMERA_LOCATIONS))),
        format_func=lambda i: camera_names[i],
    )
    selected_camera = CAMERA_LOCATIONS[selected_camera_idx]

elif source_type == "Webcam / IP Camera":
    camera_stream = st.sidebar.text_input("CCTV / RTSP Stream URL or Device ID", value="0")
    st.sidebar.caption("Use '0' for USB/built-in webcam, or RTSP/HTTP URL for CCTV camera.")
    selected_camera_idx = st.sidebar.selectbox(
        "Select CCTV Camera Preset",
        list(range(len(CAMERA_LOCATIONS))),
        format_func=lambda i: camera_names[i],
    )
    selected_camera = CAMERA_LOCATIONS[selected_camera_idx]

elif source_type == "📱 Phone Camera (Wireless / Online)":
    phone_url = phone_mgr.get_browser_stream_url()
    selected_camera = {
        "id": "phone_camera",
        "name": "Mobile Phone Camera",
        "latitude": 12.9715987,
        "longitude": 77.594566,
    }
    phone_method = st.sidebar.radio(
        "Phone Connection Mode",
        ["🌐 Instant Phone Browser (Zero Apps!)", "📶 IP Webcam / DroidCam / Stream URL"],
        index=0
    )
    if phone_method.startswith("🌐"):
        st.sidebar.markdown(
            f"""
            <div style="background-color: #1e2638; padding: 12px; border-radius: 8px; border: 1px solid #3b82f6; margin-bottom: 8px;">
                <b style="color: #60a5fa;">📲 Connect Your Phone Wirelessly:</b><br>
                1. On your phone (Chrome/Safari), open:<br>
                <a href="{phone_url}" target="_blank" style="color: #34d399; font-weight: bold; font-size: 15px;">👉 {phone_url}</a><br>
                <small style="color: #94a3b8;">(Connect to same Wi-Fi or phone hotspot)</small><br>
                2. Tap <b>'Start Camera'</b> & allow GPS location.<br>
                3. Click <b>'Start Surveillance ▶️'</b> below!
            </div>
            """,
            unsafe_allow_html=True
        )
        if phone_mgr.has_active_stream():
            st.sidebar.success("✅ Phone Camera connected and streaming live!")
        else:
            st.sidebar.info("⏳ Waiting for phone stream (open link & tap 'Start Camera')...")
    else:
        phone_stream_url = st.sidebar.text_input(
            "Phone Stream URL",
            value="http://192.168.1.100:8080/video",
            help="For Android 'IP Webcam' app (http://IP:8080/video) or DroidCam (http://IP:4747/video)"
        )
        st.sidebar.caption("💡 Tip: Open 'IP Webcam' app on phone, tap 'Start server', and enter the URL shown on your phone.")

st.sidebar.markdown("---")
st.sidebar.subheader("Camera GPS Coordinates")

# Dynamically determine default coordinates for the active camera/source
phone_loc = phone_mgr.get_phone_location()
if source_type == "📱 Phone Camera (Wireless / Online)":
    if phone_loc:
        target_cam_lat, target_cam_lon = phone_loc
        st.sidebar.success(f"📱 Synced with Mobile Phone Live GPS: {phone_loc[0]:.6f}, {phone_loc[1]:.6f}")
    else:
        target_cam_lat, target_cam_lon = 12.9715987, 77.5945660
        st.sidebar.caption("📱 Mobile Camera Mode (Awaiting live phone GPS or edit manually below)")
elif source_type == "Webcam / IP Camera":
    target_cam_lat = selected_camera["latitude"]
    target_cam_lon = selected_camera["longitude"]
    st.sidebar.caption(f"📹 Synced with CCTV Camera ({selected_camera['name']})")
else:
    target_cam_lat = selected_camera["latitude"]
    target_cam_lon = selected_camera["longitude"]
    st.sidebar.caption(f"🎥 Synced with {selected_camera['name']}")

if "camera_lat_input" not in st.session_state:
    st.session_state["camera_lat_input"] = float(target_cam_lat)
if "camera_lon_input" not in st.session_state:
    st.session_state["camera_lon_input"] = float(target_cam_lon)

camera_mode_key = f"{source_type}_{selected_camera.get('id')}_{phone_loc}"
if st.session_state.get("last_camera_mode_key") != camera_mode_key:
    st.session_state["last_camera_mode_key"] = camera_mode_key
    st.session_state["camera_lat_input"] = float(target_cam_lat)
    st.session_state["camera_lon_input"] = float(target_cam_lon)

camera_latitude = st.sidebar.number_input(
    "Latitude",
    format="%.6f",
    key="camera_lat_input"
)
camera_longitude = st.sidebar.number_input(
    "Longitude",
    format="%.6f",
    key="camera_lon_input"
)
camera_coords = (camera_latitude, camera_longitude)

with st.sidebar.expander("🏡 Protected Farm / Resident Zone (Reference)", expanded=False):
    user_latitude = st.number_input("Farm Latitude", value=12.9715987, format="%.6f", key="farm_lat_ref")
    user_longitude = st.number_input("Farm Longitude", value=77.5945660, format="%.6f", key="farm_lon_ref")
    user_coords = (user_latitude, user_longitude)

st.sidebar.markdown("---")
st.sidebar.subheader("YOLO Wildlife Detection Model")
tiger_weights = "models/best.pt" if os.path.exists("models/best.pt") else ("runs/detect/runs/tiger_detector/weights/best.pt" if os.path.exists("runs/detect/runs/tiger_detector/weights/best.pt") else "models/best.pt")
animal80_weights = "models/animals80_best.pt" if os.path.exists("models/animals80_best.pt") else ("runs/detect/runs/train/animal_80_detector/weights/best.pt" if os.path.exists("runs/detect/runs/train/animal_80_detector/weights/best.pt") else None)

model_presets = {}
if animal80_weights and os.path.exists(tiger_weights):
    model_presets["🌟 Complete Wildlife & Domestic Ensemble (best.pt + animals80 + yolov8n) [Recommended]"] = f"{tiger_weights}, {animal80_weights}, yolov8n.pt"
    model_presets["🐅 Tiger Specialist + Wildlife (best.pt + yolov8n.pt)"] = f"{tiger_weights}, yolov8n.pt"
    model_presets["🐾 80 Animals + Tiger Specialist (animals80_best.pt + best.pt)"] = f"{animal80_weights}, {tiger_weights}"
    model_presets["🐾 80 Animals + COCO Baseline (animals80_best.pt + yolov8n.pt)"] = f"{animal80_weights}, yolov8n.pt"
    model_presets["🐾 80 Animals Specialist Only (animals80_best.pt)"] = animal80_weights
elif animal80_weights:
    model_presets["🐾 80 Animals + COCO Baseline (animals80_best.pt + yolov8n.pt) [Recommended]"] = f"{animal80_weights}, yolov8n.pt"
    model_presets["🐾 80 Animals Specialist (animals80_best.pt)"] = animal80_weights

model_presets.update({
    "🐅 Tiger Specialist + Wildlife (best.pt + yolov8n.pt)": f"{tiger_weights}, yolov8n.pt",
    "🐅 Tiger Specialist Only (best.pt)": tiger_weights,
    "🐘 Base COCO Model (yolov8n.pt)": "yolov8n.pt",
    "⚙️ Custom Model Path(s)": "custom",
})
selected_preset = st.sidebar.selectbox("Select Model Mode", list(model_presets.keys()), index=0)
preset_path = model_presets[selected_preset]

if preset_path == "custom":
    model_path = st.sidebar.text_area("YOLO Model Path(s) (comma-separated)", value="models/best.pt, yolov8n.pt", height=70)
else:
    model_path = preset_path
    st.sidebar.caption(f"Active weights: `{model_path}`")
    st.sidebar.caption("💡 *Multi-model ensemble active with automated cross-species disambiguation (Tiger vs Zebra conflict resolution).*")

if "animal_detector_model_path" not in st.session_state or st.session_state["animal_detector_model_path"] != model_path:
    import os
    paths = [p.strip() for p in model_path.split(",")]
    missing = [p for p in paths if not os.path.exists(p) and p not in ["yolov8n.pt", "yolov8s-worldv2.pt"]]
    
    if missing:
        st.sidebar.error(f"Model file(s) not found: {', '.join(missing)}. Defaulting to yolov8n.pt")
        fallback_path = "yolov8n.pt"
        st.session_state["animal_detector"] = load_animal_detector(model_path=fallback_path)
        st.session_state["animal_detector_model_path"] = fallback_path
    else:
        st.session_state["animal_detector"] = load_animal_detector(model_path=model_path)
        st.session_state["animal_detector_model_path"] = model_path

is_processing = st.session_state.get("video_process_allowed", False)
if is_processing:
    if st.sidebar.button("Stop Surveillance 🛑"):
        st.session_state["video_process_allowed"] = False
        st.rerun()
else:
    if st.sidebar.button("Start Surveillance ▶️"):
        st.session_state["video_process_allowed"] = True
        st.session_state["video_logged_animals"] = []
        st.session_state["alert_cooldown_map"] = {}
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("🎯 **Custom Model Training:** Switch to the **'Model Training & Custom Dataset'** tab in the main view for the complete training studio & step-by-step guide.")

st.sidebar.markdown("---")
debug_mode = st.sidebar.checkbox("Enable Debug Mode")
detect_only_dangerous = st.sidebar.checkbox("Detect Only Dangerous Animals", value=False)
ignore_marine = st.sidebar.checkbox(
    "🌊 Ignore Marine / Sea Animals (Whale, Shark, etc.)",
    value=True,
    help="Prevents marine animal false positives (Whale, Shark, Jellyfish) in terrestrial / farm surveillance."
)
min_confidence = st.sidebar.slider(
    "Minimum Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.35,
    step=0.05,
    help="Recommended 0.30 - 0.45 for real-time video surveillance without missing animals."
)
playback_speed = st.sidebar.select_slider(
    "Surveillance Playback Speed",
    options=[0.5, 0.75, 1.0, 1.25, 1.5],
    value=1.0,
    format_func=lambda x: f"{x}x (Normal Speed)" if x == 1.0 else f"{x}x",
    help="Control surveillance playback speed. 1.0x runs at standard real-time natural speed."
)
target_processing_fps = st.sidebar.select_slider(
    "Processing Target Framerate (FPS)",
    options=[30, 60],
    value=30,
    help="Target stream processing framerate. Set to 30 FPS for standard or 60 FPS for high-framerate hardware streaming."
)
rendering_engine = st.sidebar.selectbox(
    "Video Rendering Engine",
    [
        "🚀 Hardware-Accelerated Smooth Video (Zero Seams, Continuous)",
        "🌐 Direct In-App WebSocket Images",
    ],
    index=0,
    help="Hardware-Accelerated uses native C++ browser compositor for seamless, butter-smooth video without image frame breaking."
)
st.sidebar.caption("⚡ **Active Engine:** Hardware-Accelerated MJPEG Compositor active." if rendering_engine.startswith("🚀") else "⚡ **Active Engine:** Direct In-App WebSocket active.")
show_broadcast_hud = st.sidebar.checkbox("Overlay Player Controls (LIVE, Timeline, Start/Pause)", value=True, help="Display live icon, timeline, and start-pause button over surveillance video.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <a href="https://wildlife-conservation-blockchain-production-cbf9.up.railway.app/" target="_blank" style="text-decoration: none;">
        <div style="background: linear-gradient(135deg, #1e90ff, #00bfff); color: white; padding: 12px 20px; text-align: center; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 16px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 10px;">
            🌍 Wildlife Activities
        </div>
    </a>
    """, 
    unsafe_allow_html=True
)

current_source_id = None
if source_type == "Upload Video":
    if st.session_state.get("upload_source_mode_val", "file") == "camera":
        current_source_id = f"device_camera_{device_cam_idx}"
    elif video_file is not None:
        current_source_id = video_file.name
elif source_type == "YouTube Stream" and youtube_url:
    current_source_id = youtube_url
elif source_type == "Webcam / IP Camera" and camera_stream:
    current_source_id = camera_stream
elif source_type == "📱 Phone Camera (Wireless / Online)":
    current_source_id = "phone_browser" if phone_method.startswith("🌐") else phone_stream_url

if current_source_id is not None:
    if st.session_state.get("current_source_id") != current_source_id:
        st.session_state["current_source_id"] = current_source_id
        st.session_state["video_process_allowed"] = False
        st.session_state["video_logged_animals"] = []

st.title("AI-Based Animal Intrusion Detection & Alert System")

stats = get_detection_stats()
col1, col2, col3 = st.columns(3)
col1.metric("Total Detections", stats.get("total_detections", 0))
col2.metric("High Risk Alerts", stats.get("high_risk_count", 0))
col3.metric("Low Risk Alerts", stats.get("low_risk_count", 0))

tabs = st.tabs([
    "🎥 Live Surveillance & Processing",
    "📜 Detection History & Logs",
    "🎯 Model Training & Custom Dataset",
    "👥 User Registration",
    "ℹ️ System Architecture & Info",
])

with tabs[0]:
    if source_type == "📱 Phone Camera (Wireless / Online)" and phone_method.startswith("🌐"):
        active_cam_label = "Mobile Live Video"
    elif source_type == "Upload Video" and st.session_state.get("upload_source_mode_val", "file") == "camera":
        active_cam_label = f"Device Camera {device_cam_idx} (Live)"
    else:
        active_cam_label = selected_camera.get("name", "Camera")
    
    st.subheader("Live Surveillance & Processing")
    st.write("Real-time animal intrusion detection powered by YOLOv8 and AI risk scoring.")

    if st.session_state.get("last_alert_html"):
        st.markdown(st.session_state["last_alert_html"], unsafe_allow_html=True)

    is_surveillance_active = st.session_state.get("video_process_allowed", False)

    # 1. CENTER SURVEILLANCE CONTROLS (Requirement 1)
    if not is_surveillance_active:
        # Centered Standby Video Player with YouTube-style Interface (Requirement 4)
        standby_img = generate_standby_frame(
            width=640,
            height=360,
            camera_name=active_cam_label,
            source_type_label=source_type,
        )
        st.image(cv2.cvtColor(standby_img, cv2.COLOR_BGR2RGB), channels="RGB", width='stretch')

        if source_type == "Upload Video":
            if st.session_state.get("upload_source_mode_val", "file") == "file" and video_file is None:
                st.info("📁 **No video file uploaded.** Upload an `.mp4` file in the sidebar, or click below to do surveillance from your **Device Camera**.")
                if st.button("📷 Switch to Device's Camera for Surveillance", key="quick_switch_device_btn"):
                    st.session_state["upload_source_mode_val"] = "camera"
                    st.rerun()
            elif st.session_state.get("upload_source_mode_val", "file") == "camera":
                st.success(f"📷 **Device Camera Ready:** Camera {device_cam_idx} ({selected_camera.get('name')}) is connected. Click **▶ START SURVEILLANCE** to start monitoring!")

        # Center Start Surveillance Action Button
        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
        btn_col_l, btn_col_c, btn_col_r = st.columns([1, 2, 1])
        with btn_col_c:
            if st.button("▶ START SURVEILLANCE", key="center_main_start_btn", width="stretch"):
                st.session_state["video_process_allowed"] = True
                st.session_state["surveillance_paused"] = False
                st.session_state["video_last_frame_idx"] = 0
                st.session_state["video_logged_animals"] = []
                st.session_state["alert_cooldown_map"] = {}
                st.rerun()

        # YouTube Style Description & Information Card below player (Requirement 4)
        st.markdown(
            f"""
            <div class="yt-player-card">
                <div class="yt-title">
                    <span>🎥 Surveillance Feed: {active_cam_label}</span>
                    <span class="yt-badge">STANDBY • READY TO MONITOR</span>
                    <span class="yt-badge-safe">🛡️ ZONE SECURE</span>
                </div>
                <div class="yt-meta-row">
                    <span>📍 <b>Camera GPS:</b> {camera_coords[0]:.6f}, {camera_coords[1]:.6f}</span>
                    <span>•</span>
                    <span>🎯 <b>Active Model:</b> {selected_preset.split('(')[0].strip()}</span>
                    <span>•</span>
                    <span>⚡ <b>Speed:</b> {'1.0x (Normal Speed)' if playback_speed == 1.0 else f'{playback_speed}x'} • 30 FPS Real-Time</span>
                    <span>•</span>
                    <span>🏡 <b>Protected Farm Zone:</b> {user_coords[0]:.4f}, {user_coords[1]:.4f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if current_source_id is None:
            st.info("💡 Select a video source in the sidebar or upload a clip, then click **'START SURVEILLANCE'** above.")

    else:
        # Play / Pause & Stop Buttons Centered at top of active feed
        is_paused = st.session_state.get("surveillance_paused", False)
        btn_col_l, btn_col_c, btn_col_r = st.columns([1, 3, 1])
        with btn_col_c:
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                pause_btn_text = "▶ START / RESUME" if is_paused else "⏸ PAUSE"
                if st.button(pause_btn_text, key="center_main_pause_btn", width="stretch"):
                    st.session_state["surveillance_paused"] = not is_paused
                    st.rerun()
            with b_col2:
                if st.button("🛑 STOP SURVEILLANCE", key="center_main_stop_btn", width="stretch"):
                    st.session_state["video_process_allowed"] = False
                    st.session_state["surveillance_paused"] = False
                    st.session_state["video_last_frame_idx"] = 0
                    st.rerun()

        video_source_path = None
        temp_path = None
        is_phone_browser = False
        capture = None
        debug_display = st.empty()

        try:
            is_recorded_video = (source_type == "Upload Video" and st.session_state.get("upload_source_mode_val", "file") == "file")
            is_live_stream = not is_recorded_video

            if is_recorded_video and video_file is not None:
                if (
                    "cached_temp_video_path" not in st.session_state
                    or st.session_state.get("cached_temp_video_name") != video_file.name
                    or not Path(st.session_state.get("cached_temp_video_path", "")).exists()
                ):
                    with st.spinner("Preparing surveillance video..."):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video_file.name).suffix) as tmp_file:
                            video_file.seek(0)
                            tmp_file.write(video_file.read())
                            st.session_state["cached_temp_video_path"] = tmp_file.name
                            st.session_state["cached_temp_video_name"] = video_file.name
                video_source_path = st.session_state["cached_temp_video_path"]
            elif source_type == "Upload Video" and not is_recorded_video:
                video_source_path = int(device_cam_idx)
            elif source_type == "YouTube Stream" and youtube_url:
                with st.spinner("⚡ Preparing YouTube video for ultra-smooth playback..."):
                    video_source_path, is_yt_live, yt_title = prepare_youtube_source(youtube_url)
                    is_recorded_video = not is_yt_live
                    is_live_stream = is_yt_live
                    if yt_title:
                        active_cam_label = f"YouTube: {yt_title[:28]}"
            elif source_type == "Webcam / IP Camera" and camera_stream:
                if camera_stream.isdigit():
                    video_source_path = int(camera_stream)
                else:
                    video_source_path = camera_stream
            elif source_type == "📱 Phone Camera (Wireless / Online)":
                if phone_method.startswith("🌐"):
                    is_phone_browser = True
                else:
                    video_source_path = phone_stream_url

            if not is_phone_browser:
                if video_source_path is None or str(video_source_path).strip() == "":
                    st.warning("Please provide a valid video source in the sidebar.")
                    st.session_state["video_process_allowed"] = False
                    st.stop()

                if is_live_stream and isinstance(video_source_path, str) and not video_source_path.isdigit():
                    video_source_path = normalize_stream_url(video_source_path)

                with st.spinner("Connecting to camera stream..."):
                    if is_recorded_video:
                        capture = cv2.VideoCapture(video_source_path)
                    else:
                        capture = FastLiveCapture(video_source_path, max_width=640)

                if not capture.isOpened():
                    st.error(
                        f"❌ **Could not connect to camera/stream at:** `{video_source_path}`\n\n"
                        "Check your stream URL and network connection."
                    )
                    st.session_state["video_process_allowed"] = False
                    st.stop()

            # Detect native video framerate to maintain 1.0x normal real-time speed
            native_fps = 30.0
            if is_recorded_video and capture:
                try:
                    f = float(capture.get(cv2.CAP_PROP_FPS) or 0)
                    if 10.0 <= f <= 120.0:
                        native_fps = f
                except Exception:
                    pass
            elif hasattr(capture, "get_fps"):
                native_fps = capture.get_fps()
            elif hasattr(capture, "cap"):
                try:
                    f = float(capture.cap.get(cv2.CAP_PROP_FPS) or 0)
                    if 10.0 <= f <= 120.0:
                        native_fps = f
                except Exception:
                    pass

            # Enforce normal 1.0x real-world playback speed (multiplied by user playback speed setting)
            base_fps = native_fps * float(playback_speed)
            video_fps = min(float(target_processing_fps), max(10.0, base_fps))
            target_frame_dt = 1.0 / max(10.0, min(120.0, video_fps))

            frame_display = st.empty()
            status_display = st.empty()
            player_meta_display = st.empty()
            debug_display = st.empty()
            progress_bar = None
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if (capture and is_recorded_video) else 0
            frame_index = 0
            if is_recorded_video and capture:
                last_saved_idx = st.session_state.get("video_last_frame_idx", 0)
                if 0 < last_saved_idx < frame_count:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, last_saved_idx)
                    frame_index = last_saved_idx

            if "last_annotated_frame" not in st.session_state or st.session_state["last_annotated_frame"] is None:
                if capture and capture.isOpened():
                    _init_f = None
                    for _ in range(8):
                        _ret, _f = capture.read()
                        if _ret and _f is not None:
                            _init_f = _f
                            break
                        time.sleep(0.04)
                    if _init_f is not None:
                        if _init_f.shape[1] > 640:
                            _h = int(_init_f.shape[0] * (640 / _init_f.shape[1]))
                            _init_f = cv2.resize(_init_f, (640, _h), interpolation=cv2.INTER_LINEAR)
                        st.session_state["last_annotated_frame"] = _init_f
                        if is_recorded_video:
                            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

            st.session_state["alert_cooldown_map"] = st.session_state.get("alert_cooldown_map", {})

            phone_mgr = PhoneCameraManager.get_instance(8088)
            highest_risk_state = "LOW"
            last_meta_render_time = 0.0
            last_threat_state = None
            fps_history = []
            actual_fps = float(video_fps)
            last_frame_seq = -1
            loop_start_perf = time.perf_counter()

            # Tune Python GC thresholds during active surveillance to prevent periodic GC pause stutters
            import gc
            gc.set_threshold(50000, 20, 20)

            use_hw_stream = rendering_engine.startswith("🚀")
            if use_hw_stream:
                import streamlit.components.v1 as components
                stream_html = f"""
                <!DOCTYPE html>
                <html>
                <head>
                <meta charset="utf-8">
                <style>
                  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
                  body {{
                    background: transparent;
                    overflow: hidden;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    width: 100%;
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                  }}
                  .player-container {{
                    position: relative;
                    width: 100%;
                    max-width: 100%;
                    aspect-ratio: 16 / 9;
                    background: #000;
                    border-radius: 12px;
                    overflow: hidden;
                    box-shadow: 0 8px 30px rgba(0,0,0,0.6);
                    border: 1px solid rgba(255,255,255,0.12);
                    display: flex;
                    justify-content: center;
                    align-items: center;
                  }}
                  canvas {{
                    width: 100%;
                    height: 100%;
                    object-fit: contain;
                    display: block;
                    background: #000;
                  }}
                  img.fallback-stream {{
                    display: none;
                    width: 100%;
                    height: 100%;
                    object-fit: contain;
                    background: #000;
                  }}
                  .engine-pill {{
                    position: absolute;
                    top: 10px;
                    right: 12px;
                    background: rgba(16, 185, 129, 0.2);
                    border: 1px solid rgba(16, 185, 129, 0.4);
                    color: #34d399;
                    font-size: 10px;
                    font-weight: 700;
                    padding: 2px 7px;
                    border-radius: 4px;
                    pointer-events: none;
                    display: flex;
                    align-items: center;
                    gap: 5px;
                    z-index: 5;
                    backdrop-filter: blur(4px);
                  }}
                  .engine-dot {{
                    width: 6px;
                    height: 6px;
                    border-radius: 50%;
                    background: #10b981;
                  }}
                </style>
                </head>
                <body>
                  <div class="player-container">
                    <canvas id="stream-canvas" width="640" height="360"></canvas>
                    <img id="fallback-stream" class="fallback-stream" alt="Surveillance Stream" />
                    <div class="engine-pill">
                      <span class="engine-dot"></span>
                      <span>CONTINUOUS VSYNC FEED</span>
                    </div>
                  </div>
                  <script>
                    const host = window.location.hostname || 'localhost';
                    const streamUrl = 'http://' + host + ':8088/surveillance_feed';
                    const canvas = document.getElementById('stream-canvas');
                    const ctx = canvas.getContext('2d', {{ alpha: false, desynchronized: true }});
                    const fallbackImg = document.getElementById('fallback-stream');

                    let nextBitmap = null;
                    let isRendering = false;

                    function renderLoop() {{
                      if (nextBitmap) {{
                        if (canvas.width !== nextBitmap.width || canvas.height !== nextBitmap.height) {{
                          canvas.width = nextBitmap.width;
                          canvas.height = nextBitmap.height;
                        }}
                        // Atomic GPU blit synchronized with monitor VSync - zero clearing, zero flicker
                        ctx.drawImage(nextBitmap, 0, 0);
                        nextBitmap.close();
                        nextBitmap = null;
                      }}
                      requestAnimationFrame(renderLoop);
                    }}

                    function findHeaderEnd(buf) {{
                      for (let i = 0; i < buf.length - 3; i++) {{
                        if (buf[i] === 13 && buf[i+1] === 10 && buf[i+2] === 13 && buf[i+3] === 10) {{
                          return i;
                        }}
                      }}
                      return -1;
                    }}

                    async function startContinuousStream() {{
                      try {{
                        const response = await fetch(streamUrl);
                        if (!response.body) throw new Error("ReadableStream not supported");
                        const reader = response.body.getReader();

                        if (!isRendering) {{
                          isRendering = true;
                          requestAnimationFrame(renderLoop);
                        }}

                        let buffer = new Uint8Array(0);

                        while (true) {{
                          const {{ value, done }} = await reader.read();
                          if (done) break;

                          const combined = new Uint8Array(buffer.length + value.length);
                          combined.set(buffer);
                          combined.set(value, buffer.length);
                          buffer = combined;

                          while (true) {{
                            const headerEnd = findHeaderEnd(buffer);
                            if (headerEnd === -1) break;

                            let headerStr = '';
                            const scanLen = Math.min(headerEnd, 200);
                            for (let i = 0; i < scanLen; i++) {{
                              headerStr += String.fromCharCode(buffer[i]);
                            }}

                            const match = /content-length:\s*(\d+)/i.exec(headerStr);
                            if (!match) {{
                              buffer = buffer.subarray(headerEnd + 4);
                              continue;
                            }}

                            const contentLength = parseInt(match[1], 10);
                            const bodyStart = headerEnd + 4;
                            const bodyEnd = bodyStart + contentLength;

                            if (buffer.length < bodyEnd) {{
                              break; // Need more incoming bytes
                            }}

                            const jpegSlice = buffer.slice(bodyStart, bodyEnd);
                            buffer = buffer.subarray(bodyEnd);

                            try {{
                              // Hardware decode off main thread on GPU
                              const blob = new Blob([jpegSlice], {{ type: 'image/jpeg' }});
                              const bmp = await createImageBitmap(blob);
                              if (nextBitmap) nextBitmap.close();
                              nextBitmap = bmp;
                            }} catch (e) {{}}
                          }}
                        }}
                      }} catch (err) {{
                        console.warn("VSync canvas reconnecting or falling back...", err);
                        canvas.style.display = 'none';
                        fallbackImg.style.display = 'block';
                        fallbackImg.src = streamUrl + '?t=' + Date.now();
                        fallbackImg.onerror = function() {{
                          setTimeout(() => {{
                            fallbackImg.src = streamUrl + '?t=' + Date.now();
                          }}, 1000);
                        }};
                      }}
                    }}

                    startContinuousStream();
                  </script>
                </body>
                </html>
                """
                with frame_display:
                    components.html(stream_html, height=430)
            else:
                if st.session_state.get("last_annotated_frame") is not None:
                    _, init_buf = cv2.imencode('.jpg', st.session_state["last_annotated_frame"], [cv2.IMWRITE_JPEG_QUALITY, 75])
                    frame_display.image(init_buf.tobytes(), width='stretch')
                else:
                    _init_standby = generate_standby_frame(width=640, height=360, camera_name=active_cam_label, source_type_label=source_type)
                    frame_display.image(cv2.cvtColor(_init_standby, cv2.COLOR_BGR2RGB), channels="RGB", width='stretch')

            # Render initial metadata card once
            player_meta_display.markdown(
                f"""
                <div class="yt-player-card">
                    <div class="yt-title">
                        <span>🎥 {active_cam_label}</span>
                        <span class="{'yt-badge-live' if is_live_stream else 'yt-badge'}">
                            {'● LIVE BROADCAST' if is_live_stream else 'RECORDED SURVEILLANCE'}
                        </span>
                        <span class="yt-badge-safe">🛡️ PERIMETER SECURE</span>
                    </div>
                    <div class="yt-meta-row">
                        <span>📍 <b>Camera GPS:</b> {camera_coords[0]:.6f}, {camera_coords[1]:.6f}</span>
                        <span>•</span>
                        <span>🎯 <b>Active Model:</b> {selected_preset.split('(')[0].strip()}</span>
                        <span>•</span>
                        <span>⚡ <b>Speed:</b> {'1.0x (Normal Speed)' if playback_speed == 1.0 else f'{playback_speed}x'} ({int(round(native_fps))} Native FPS)</span>
                        <span>•</span>
                        <span>🏡 <b>Protected Farm Zone:</b> {user_coords[0]:.4f}, {user_coords[1]:.4f}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Asynchronous detector decouples YOLO inference so video streams at full 60 FPS!
            async_detector = AsyncAnimalDetector(st.session_state["animal_detector"])

            try:
                next_frame_time = time.perf_counter()
                while (is_phone_browser or (capture and capture.isOpened())):
                    frame_start_time = time.perf_counter()

                    if not st.session_state.get("video_process_allowed"):
                        break

                    # When paused, hold the current surveillance frame with player overlay & center play icon
                    if st.session_state.get("surveillance_paused", False):
                        if st.session_state.get("last_annotated_frame") is not None:
                            paused_frame = draw_player_overlay(
                                st.session_state["last_annotated_frame"].copy(),
                                current_frame=frame_index,
                                total_frames=frame_count,
                                fps=video_fps,
                                is_live=is_live_stream,
                                camera_name=active_cam_label,
                                show_center_play=True,
                                is_paused=True,
                                status_label="SURVEILLANCE PAUSED",
                            )
                            _, p_buf = cv2.imencode('.jpg', paused_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                            p_bytes = p_buf.tobytes()
                            phone_mgr.broadcast_surveillance_frame(p_bytes)
                            if not use_hw_stream:
                                frame_display.image(p_bytes, width='stretch')
                        time.sleep(0.04)
                        continue

                    if is_phone_browser:
                        frame = phone_mgr.get_latest_frame()
                        if frame is None:
                            status_display.warning(f"⏳ Waiting for phone camera stream... Open [{phone_mgr.get_browser_stream_url()}]({phone_mgr.get_browser_stream_url()}) on phone & tap 'Start Camera'.")
                            time.sleep(0.04)
                            continue
                        live_phone_loc = phone_mgr.get_phone_location()
                        if live_phone_loc:
                            camera_coords = live_phone_loc
                    else:
                        if is_live_stream and hasattr(capture, "read_new"):
                            success, frame, last_frame_seq = capture.read_new(last_frame_seq, timeout=target_frame_dt)
                            if not success or frame is None:
                                time.sleep(0.002)
                                continue
                        else:
                            success, frame = capture.read()
                            if not success:
                                if is_live_stream:
                                    time.sleep(0.02)
                                    continue
                                break

                    # Keep frame resolution balanced for ultra-smooth video streaming
                    if frame is not None and frame.shape[1] > 640:
                        h = int(frame.shape[0] * (640 / frame.shape[1]))
                        frame = cv2.resize(frame, (640, h), interpolation=cv2.INTER_LINEAR)

                    # Send latest frame to background YOLO detector (non-blocking!)
                    try:
                        async_detector.update_frame(
                            frame,
                            detect_only_dangerous=detect_only_dangerous,
                            min_confidence=float(min_confidence),
                            ignore_marine=ignore_marine,
                        )
                    except TypeError:
                        async_detector.update_frame(
                            frame,
                            detect_only_dangerous=detect_only_dangerous,
                            min_confidence=float(min_confidence),
                        )

                    # Draw model bounding boxes cleanly on top of the original video (clean video as it is!)
                    annotated_frame, new_detections = async_detector.render_and_get_alerts(frame)

                    st.session_state["last_annotated_frame"] = annotated_frame
                    st.session_state["video_last_frame_idx"] = frame_index

                    # Draw player overlay with prominent LIVE icon, timeline scrubber, and start-pause button
                    if show_broadcast_hud:
                        overlay_status_pill = "Surveillance Active"
                        if async_detector.active_boxes:
                            overlay_status_pill = f"DETECTED: {async_detector.active_boxes[0][1].upper()}"
                        annotated_frame = draw_player_overlay(
                            annotated_frame,
                            current_frame=frame_index,
                            total_frames=frame_count,
                            fps=video_fps,
                            is_live=is_live_stream,
                            camera_name=active_cam_label,
                            show_center_play=False,
                            is_paused=st.session_state.get("surveillance_paused", False),
                            status_label=overlay_status_pill,
                        )

                    # High-speed turbo JPEG encoding (<0.8ms) for ultra-smooth fluid video transmission
                    _, jpeg_buf = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 65, cv2.IMWRITE_JPEG_OPTIMIZE, 0])
                    jpeg_bytes = jpeg_buf.tobytes()

                    # Push frame to native hardware-accelerated browser stream for external mobile clients
                    phone_mgr.broadcast_surveillance_frame(jpeg_bytes)

                    # Update Streamlit dashboard image display if using standard WebSocket mode
                    if not use_hw_stream:
                        frame_display.image(jpeg_bytes, width='stretch')

                    # Process alert triggers and risk evaluation
                    if new_detections:
                        risk_messages = []
                        highest_risk = "LOW"
                        for animal_name, confidence in new_detections:
                            if confidence < min_confidence:
                                continue

                            if animal_name in st.session_state["video_logged_animals"]:
                                continue

                            distance_km = calculate_distance(camera_coords, user_coords)
                            risk = evaluate_risk(animal_name, distance_km)

                            if debug_mode:
                                debug_display.write([{"animal": animal_name, "distance_km": distance_km, "risk": risk}])

                            log_detection_async(
                                animal_name=animal_name,
                                confidence=confidence,
                                risk_level=risk["risk_level"],
                                camera_id=selected_camera["id"],
                                camera_loc=f"{camera_coords[0]:.6f}, {camera_coords[1]:.6f}",
                                distance_km=distance_km,
                            )
                            st.session_state["video_logged_animals"].append(animal_name)

                            now = time.time()
                            last_alert_time = st.session_state["alert_cooldown_map"].get(animal_name, 0)
                            alert_allowed = now - last_alert_time >= 60.0

                            if risk["risk_level"] == "HIGH":
                                highest_risk = "HIGH"

                            if alert_allowed:
                                if debug_mode:
                                    alert_result = {"status": "skipped", "message": "DEBUG: Alert Skipped"}
                                else:
                                    # Asynchronously dispatch alert in background thread without blocking video rendering
                                    st.session_state["alert_manager"].send_alert_async(
                                        risk_level=risk["risk_level"],
                                        animal_name=animal_name,
                                        distance_km=distance_km,
                                        camera_id=selected_camera["id"],
                                        users=None,
                                        detect_only_dangerous=detect_only_dangerous,
                                        confidence=confidence
                                    )
                                st.session_state["alert_cooldown_map"][animal_name] = now

                            risk_messages.append(
                                f"{animal_name.title()} ({confidence:.2f}) - {risk['risk_level']} - {risk['reason']}"
                            )

                        highest_risk_state = highest_risk
                        # Only update status banner when risk level changes to prevent DOM message flooding
                        if highest_risk_state != last_threat_state:
                            banner_color = "#3b1818" if highest_risk == "HIGH" else "#143322"
                            border_color = "#ef4444" if highest_risk == "HIGH" else "#10b981"
                            banner_html = (
                                f"<div style='padding:12px 18px; background-color:{banner_color}; border: 1px solid {border_color}; border-radius:10px; margin-bottom: 12px; color: #fff;'>"
                                f"<strong>🚨 CURRENT THREAT STATUS:</strong> {highest_risk} RISK <br> {'<br>'.join(risk_messages)}"
                                f"</div>"
                            )
                            status_display.markdown(banner_html, unsafe_allow_html=True)
                            st.session_state["last_alert_html"] = banner_html

                    # Only update metadata card when threat state changes to avoid UI congestion & DOM reflow stalls
                    if highest_risk_state != last_threat_state:
                        last_threat_state = highest_risk_state
                        player_meta_display.markdown(
                            f"""
                            <div class="yt-player-card">
                                <div class="yt-title">
                                    <span>🎥 {active_cam_label}</span>
                                    <span class="{'yt-badge-live' if is_live_stream else 'yt-badge'}">
                                        {'● LIVE BROADCAST' if is_live_stream else 'RECORDED SURVEILLANCE'}
                                    </span>
                                    <span class="{'yt-badge-safe' if highest_risk_state != 'HIGH' else 'yt-badge-live'}">
                                        {f'🚨 {highest_risk_state} RISK DETECTED' if highest_risk_state == 'HIGH' else '🛡️ PERIMETER SECURE'}
                                    </span>
                                </div>
                                <div class="yt-meta-row">
                                    <span>📍 <b>Camera GPS:</b> {camera_coords[0]:.6f}, {camera_coords[1]:.6f}</span>
                                    <span>•</span>
                                    <span>🎯 <b>Active Model:</b> {selected_preset.split('(')[0].strip()}</span>
                                    <span>•</span>
                                    <span>⚡ <b>Speed:</b> {'1.0x (Normal Speed)' if playback_speed == 1.0 else f'{playback_speed}x'} • {int(round(actual_fps))} FPS</span>
                                    <span>•</span>
                                    <span>🏡 <b>Protected Farm Zone:</b> {user_coords[0]:.4f}, {user_coords[1]:.4f}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    frame_index += 1
                    if progress_bar is not None and frame_count > 0:
                        if frame_index % 10 == 0:
                            progress_bar.progress(min(frame_index / frame_count, 1.0))

                    # High-precision drift-compensating frame pacing
                    if is_recorded_video:
                        next_frame_time += target_frame_dt
                        now = time.perf_counter()
                        sleep_needed = next_frame_time - now
                        if sleep_needed > 0.001:
                            time.sleep(sleep_needed)
                        elif sleep_needed < -0.10:
                            # If stalled by >100ms, resync timeline anchor to prevent burst catch-up
                            next_frame_time = time.perf_counter()
                    else:
                        time.sleep(0.001)

                    # Rolling FPS measurement (accurately reflects real browser delivery rate)
                    frame_dur = time.perf_counter() - frame_start_time
                    if frame_dur > 0:
                        fps_history.append(1.0 / frame_dur)
                        if len(fps_history) > 30:
                            fps_history.pop(0)
                        actual_fps = sum(fps_history) / len(fps_history)

            finally:
                import gc
                gc.set_threshold(700, 10, 10)
                async_detector.stop()
                if phone_mgr:
                    try:
                        standby_frame = generate_standby_frame(width=640, height=360, camera_name=active_cam_label, source_type_label=source_type)
                        _, standby_buf = cv2.imencode('.jpg', standby_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        phone_mgr.broadcast_surveillance_frame(standby_buf.tobytes())
                    except Exception:
                        pass

            if capture is not None:
                capture.release()
            st.success("Surveillance stream stopped.")
            st.session_state["video_process_allowed"] = False
            st.session_state["video_logged_animals"] = []
            st.session_state["surveillance_paused"] = False
            st.session_state["video_last_frame_idx"] = 0
            st.rerun()

        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
        finally:
            if temp_path:
                try:
                    Path(temp_path).unlink()
                except Exception:
                    pass

with tabs[1]:
    st.subheader("Detection History & Logs")
    if st.button("Delete All Records", key="delete_all_records_btn"):
        delete_all_detections()
        st.success("All detection history cleared.")
        st.rerun()

    detections_df = get_all_detections()
    if detections_df.empty:
        st.info("No detection history available yet.")
    else:
        risk_filter = st.selectbox("Filter by Risk Level", ["All", "HIGH", "LOW"])
        if risk_filter != "All":
            detections_df = detections_df[detections_df["risk_level"] == risk_filter]
        st.dataframe(detections_df.sort_values(by="timestamp", ascending=False), width='stretch')

with tabs[2]:
    st.subheader("🎯 Custom Dataset Model Training (YOLOv8)")
    st.markdown("Train or fine-tune YOLO models on custom animal datasets (Tiger, Leopard, Elephant, Wild Boar, etc.).")

    col_train_guide, col_train_form = st.columns([1.1, 0.9])

    with col_train_guide:
        st.markdown(
            """
            ### 📋 Steps to Train Model on Custom Dataset (Guide)

            #### 1. Data Collection & Annotation
            - Collect high-quality images of target wildlife from camera traps, Roboflow, or Kaggle.
            - Annotate bounding boxes using **Roboflow** (recommended) or **LabelImg**.
            - Format must be **YOLOv8** (`class_id x_center y_center width height` normalized between `0.0` and `1.0`).

            #### 2. Dataset Folder Structure
            Ensure your dataset is organized in standard YOLO layout:
            ```text
            dataset_root/
            ├── data.yaml
            ├── images/
            │   ├── train/  (training images)
            │   └── val/    (validation images)
            └── labels/
                ├── train/  (training labels .txt)
                └── val/    (validation labels .txt)
            ```

            #### 3. Creating `data.yaml`
            Specify paths and class definitions:
            ```yaml
            path: ./tiger_dataset  # dataset root
            train: images/train
            val: images/val

            nc: 1
            names: ['tiger']
            ```

            #### 4. Training Methods
            - **In-App Training:** Use the panel on the right to start training with 1 click.
            - **Python Script:** Run `python train_tiger_model.py` in your terminal.
            - **CLI Command:**
              ```bash
              yolo detect train data=tiger_dataset/data.yaml model=yolov8n.pt epochs=50 imgsz=640 batch=16
              ```

            #### 5. Deploy Trained Weights
            Your best weights will be saved to:
            `runs/train/<run_name>/weights/best.pt`
            Copy or load them directly into the surveillance system!
            """
        )

    with col_train_form:
        st.markdown("### 🚀 Launch Custom Model Training")
        
        default_yaml = "Animal Dataset/data.yaml" if os.path.exists("Animal Dataset/data.yaml") else ("tiger_dataset/data.yaml" if os.path.exists("tiger_dataset/data.yaml") else "data/data.yaml")
        custom_yaml_path = st.text_input("Dataset YAML Path", value=default_yaml, help="Path to your dataset's data.yaml file")

        # Dataset Validation Status
        if os.path.exists(custom_yaml_path):
            st.success(f"✅ Found dataset YAML at: `{custom_yaml_path}`")
            try:
                import yaml
                with open(custom_yaml_path, "r") as f:
                    yaml_data = yaml.safe_load(f)
                class_names = yaml_data.get("names", [])
                st.caption(f"📊 Classes defined ({len(class_names)}): `{class_names}`")
            except Exception:
                pass
        else:
            st.warning(f"⚠️ `{custom_yaml_path}` does not exist yet. Please extract or configure your dataset.")

        c_ep, c_bs = st.columns(2)
        with c_ep:
            ui_epochs = st.number_input("Epochs", min_value=1, max_value=500, value=30, help="30-50 epochs recommended for fine-tuning")
        with c_bs:
            ui_batch = st.selectbox("Batch Size", options=[4, 8, 16, 32], index=2, help="16 is optimal for CPU/GPU balance")

        c_sz, c_md = st.columns(2)
        with c_sz:
            ui_imgsz = st.selectbox("Image Size", options=[320, 480, 640], index=2, help="640 for best precision, 320 for fastest training")
        with c_md:
            ui_base_model = st.selectbox("Base Pretrained Model", options=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)

        auto_load = st.checkbox("Auto-load trained weights into active surveillance after training", value=True)

        if st.button("🚀 Start Custom Model Training", width="stretch"):
            if not os.path.exists(custom_yaml_path):
                st.error(f"Cannot find dataset YAML at `{custom_yaml_path}`. Please verify the path.")
            else:
                with st.spinner(f"Training YOLOv8 on {custom_yaml_path} for {ui_epochs} epochs..."):
                    try:
                        best_weights_path = train_yolov8(
                            data_yaml=custom_yaml_path,
                            epochs=int(ui_epochs),
                            imgsz=int(ui_imgsz),
                            batch=int(ui_batch),
                            base_model=ui_base_model,
                        )
                        st.success(f"🎉 Training Complete! Best weights saved to: `{best_weights_path}`")
                        if auto_load and os.path.exists(best_weights_path):
                            st.session_state["animal_detector"] = load_animal_detector(model_path=best_weights_path)
                            st.session_state["animal_detector_model_path"] = best_weights_path
                            st.success(f"✅ Loaded `{best_weights_path}` as active surveillance model!")
                    except Exception as e:
                        st.error(f"Training failed: {e}")

        # Quick Model Deployer
        st.markdown("---")
        st.markdown("### 🔄 Active Model Deployer")
        existing_weights = []
        for cand in [
            "models/best.pt",
            "runs/train/animal_80_detector/weights/best.pt",
            "runs/detect/runs/tiger_detector/weights/best.pt",
            "runs/detect/weights/best.pt",
        ]:
            if os.path.exists(cand) and cand not in existing_weights:
                existing_weights.append(cand)
        runs_train_dir = Path("runs/train")
        if runs_train_dir.exists():
            for p in runs_train_dir.glob("**/best.pt"):
                str_p = str(p).replace("\\", "/")
                if str_p not in existing_weights:
                    existing_weights.append(str_p)
        if existing_weights:
            selected_weight = st.selectbox("Select Trained Weights to Deploy", existing_weights)
            if st.button("Load Selected Weights into Surveillance", width="stretch"):
                st.session_state["animal_detector"] = load_animal_detector(model_path=selected_weight)
                st.session_state["animal_detector_model_path"] = selected_weight
                st.success(f"Active model updated to `{selected_weight}`!")
        else:
            st.caption("No custom trained weights found in `models/` or `runs/` yet.")

with tabs[3]:
    st.subheader("User Registration")
    st.markdown("Register new users to receive SMS and Email alerts when a high-risk animal is detected.")
    
    with st.form("registration_form"):
        new_username = st.text_input("Username")
        new_phone = st.text_input("Phone Number (include country code, e.g., +1234567890)")
        new_email = st.text_input("Email Address")
        new_password = st.text_input("Password", type="password")
        submit_reg = st.form_submit_button("Register User")
        
        if submit_reg:
            if not new_username or not new_phone or not new_email or not new_password:
                st.error("Please fill in all fields.")
            else:
                try:
                    register_user(new_username, new_phone, new_email, new_password)
                    st.success(f"User {new_username} registered successfully! They will now receive alerts.")
                except Exception as e:
                    st.error(f"Failed to register user: {e}")
                    
    st.markdown("---")
    col1, col2, col3 = st.columns([0.6, 0.2, 0.2])
    with col1:
        st.subheader("Registered Users")
    with col2:
        if st.button("Reload Users 🔄", key="reload_users_btn", width="stretch"):
            st.rerun()
    with col3:
        if st.button("Sync Mobile 📥", key="sync_mobile_btn", width="stretch", help="Import all Firebase mobile users into registered users"):
            firebase_users = st.session_state["alert_manager"].get_firebase_users()
            current_users = get_all_users()
            existing_emails = {u["email"] for u in current_users if u.get("email")}
            count = 0
            for fb_u in firebase_users:
                fb_email = fb_u.get("email")
                if fb_email and fb_email != "Unknown" and fb_email not in existing_emails:
                    uname = fb_email.split("@")[0]
                    phone = fb_u.get("phone") if fb_u.get("phone") != "Not Provided" else ""
                    register_user(uname, phone, fb_email, "default123")
                    count += 1
            if count > 0:
                st.success(f"Successfully imported {count} mobile user(s) into database!")
            else:
                st.info("All mobile users are already in the database.")
            st.rerun()

    users = get_all_users()
    if users:
        # Display users without showing passwords
        display_users = [{"ID": u["id"], "Username": u["username"], "Phone": u["phone"], "Email": u["email"]} for u in users]
        st.dataframe(display_users, width="stretch")
        
        st.markdown("---")
        st.subheader("Edit User")
        user_to_edit = st.selectbox("Select User to Edit", users, format_func=lambda u: f"{u['id']} - {u['username']} ({u['email']})")
        if user_to_edit:
            with st.form("edit_form"):
                edit_username = st.text_input("Username", value=user_to_edit["username"])
                edit_phone = st.text_input("Phone Number", value=user_to_edit["phone"])
                edit_email = st.text_input("Email Address", value=user_to_edit["email"])
                edit_password = st.text_input("New Password (leave blank to keep current)", type="password")
                submit_edit = st.form_submit_button("Update User")
                
                if submit_edit:
                    if not edit_username or not edit_phone or not edit_email:
                        st.error("Username, Phone, and Email are required.")
                    else:
                        try:
                            update_user(user_to_edit["id"], edit_username, edit_phone, edit_email, edit_password if edit_password else None)
                            st.success(f"User {edit_username} updated successfully!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to update user: {e}")
    else:
        st.info("No users registered yet. Register a user in the form above, or click 'Sync Mobile 📥' to import mobile app users.")

    st.markdown("---")
    st.subheader("Mobile App Users (Firebase)")
    firebase_users = st.session_state["alert_manager"].get_firebase_users()
    if firebase_users:
        display_fb = [{k: v for k, v in u.items() if k != "id"} for u in firebase_users]
        st.dataframe(display_fb, width="stretch")
        
        with st.expander("✏️ Edit Mobile App User (Firebase)"):
            fb_to_edit = st.selectbox(
                "Select Mobile User to Edit",
                firebase_users,
                format_func=lambda u: f"{u.get('email', 'User')} ({u.get('phone', 'No Phone')})"
            )
            if fb_to_edit:
                with st.form("edit_firebase_form"):
                    current_phone = fb_to_edit.get("phone", "")
                    if current_phone == "Not Provided":
                        current_phone = ""
                    new_fb_phone = st.text_input("Mobile Phone Number (e.g. +917276123098)", value=current_phone)
                    new_fb_email = st.text_input("Email Address", value=fb_to_edit.get("email", ""))
                    submit_fb = st.form_submit_button("Update Firebase User")
                    if submit_fb:
                        success = st.session_state["alert_manager"].update_firebase_user(
                            fb_to_edit["id"],
                            phone=new_fb_phone,
                            email=new_fb_email
                        )
                        if success:
                            st.success(f"Mobile user {new_fb_email} updated successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to update Firebase user.")
    else:
        st.info("No mobile app users found.")

with tabs[4]:
    st.subheader("System Architecture & Info")
    st.markdown(
        """
        **System Workflow**

        1. Upload a surveillance video and select the camera location.
        2. Each frame is processed by a YOLO model for animal detection.
        3. Detected animals are evaluated for risk using GPS distance and danger level.
        4. Alerts are logged to the SQLite database and urgent voice calls are made for high-risk events.
        5. The dashboard displays detection history, risk counts, and live surveillance feedback.
        """
    )
    st.markdown("**Group:** G-28")
    st.markdown("**Team Members:** Samarth Patil, Samarth Maske, Vanshika Gurav.")
    st.markdown(
        "This project uses OpenCV, YOLO via Ultralytics, Geopy for distance calculations, Twilio Voice for urgent alerts, and Streamlit for the web dashboard."
    )

