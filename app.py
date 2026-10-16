import sys
import os
import time
import tempfile
from pathlib import Path

# Silence harmless Windows asyncio ConnectionResetError (WinError 10054) on browser reload/disconnect
if sys.platform == "win32":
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
    register_user,
    get_all_users,
    update_user,
)
from src.detector import AnimalDetector
from src.risk_engine import calculate_distance, evaluate_risk
from src.train import train_yolov8
from src.phone_stream import PhoneCameraManager, FastLiveCapture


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


DEFAULT_ACTIVE_MODEL = "runs/detect/runs/tiger_detector/weights/best.pt, yolov8n.pt"


@st.cache_resource
def load_animal_detector(model_path: str = DEFAULT_ACTIVE_MODEL):
    return AnimalDetector(model_path=model_path)


st.set_page_config(page_title="Animal Intrusion Detection", layout="wide")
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

camera_names = [f"{camera['name']} ({camera['latitude']}, {camera['longitude']})" for camera in CAMERA_LOCATIONS]

if source_type == "Upload Video":
    video_file = st.sidebar.file_uploader("Upload Surveillance Video", type=["mp4", "avi"])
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
model_presets = {
    "🐅 Tiger Specialist + Wildlife (best.pt + yolov8n.pt)": f"{tiger_weights}, yolov8n.pt",
    "🐅 Tiger Specialist Only (best.pt)": tiger_weights,
    "🦁 All Wild Animals (YOLO-World + Tiger Specialist)": f"yolov8s-worldv2.pt, {tiger_weights}",
    "🌍 YOLO-World (Open-Vocabulary All Wildlife)": "yolov8s-worldv2.pt",
    "🐘 Base COCO Model (yolov8n.pt)": "yolov8n.pt",
    "⚙️ Custom Model Path(s)": "custom",
}
selected_preset = st.sidebar.selectbox("Select Model Mode", list(model_presets.keys()), index=0)
preset_path = model_presets[selected_preset]

if preset_path == "custom":
    model_path = st.sidebar.text_area("YOLO Model Path(s) (comma-separated)", value="yolov8s-worldv2.pt, yolov8n.pt", height=70)
else:
    model_path = preset_path
    st.sidebar.caption(f"Active weights: `{model_path}`")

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
st.sidebar.subheader("YOLOv8 Training")
train_data_yaml = st.sidebar.text_input("Data YAML Path", value="data/data.yaml")
train_epochs = st.sidebar.slider("Epochs", min_value=1, max_value=500, value=50)
train_imgsz = st.sidebar.selectbox("Image Size", options=[320, 480, 640, 800, 1024], index=2)
train_batch = st.sidebar.selectbox("Batch Size", options=[4, 8, 16, 32], index=2)
start_training = st.sidebar.button("Start Training")
training_output = st.sidebar.empty()

st.sidebar.markdown("---")
debug_mode = st.sidebar.checkbox("Enable Debug Mode")
detect_only_dangerous = st.sidebar.checkbox("Detect Only Dangerous Animals", value=False)
min_confidence = st.sidebar.slider("Minimum Confidence Threshold", min_value=0.1, max_value=1.0, value=0.45, step=0.05)
frame_skip = st.sidebar.select_slider("Frame Step (Processing Speed)", options=[1, 2, 3, 4], value=2, help="Process every Nth frame. Step 2 or 3 gives 2x-3x faster, smoother surveillance playback on CPU.")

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
if source_type == "Upload Video" and video_file is not None:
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

tabs = st.tabs(["Live Surveillance & Processing", "Detection History & Logs", "User Registration", "System Architecture & Info"])

with tabs[0]:
    st.subheader("Live Surveillance & Processing")
    st.write("Process live streams or recorded video for animal intrusion detection.")

    if st.session_state.get("last_alert_html"):
        st.markdown(st.session_state["last_alert_html"], unsafe_allow_html=True)

    if st.session_state.get("video_process_allowed"):
        video_source_path = None
        temp_path = None
        is_phone_browser = False
        capture = None
        debug_display = st.empty()
        try:
            if source_type == "Upload Video" and video_file is not None:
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
            elif source_type == "YouTube Stream" and youtube_url:
                with st.spinner("Extracting YouTube stream..."):
                    import yt_dlp
                    ydl_opts = {'format': 'bestvideo/best', 'quiet': True, 'no_warnings': True}
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info_dict = ydl.extract_info(youtube_url, download=False)
                        video_source_path = info_dict.get('url', None)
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

            is_snapshot_stream = False
            snapshot_url = None

            if not is_phone_browser:
                if video_source_path is None or str(video_source_path).strip() == "":
                    st.warning("Please provide a valid video source.")
                    st.session_state["video_process_allowed"] = False
                    st.stop()

                if source_type != "Upload Video" and isinstance(video_source_path, str) and not video_source_path.isdigit():
                    video_source_path = normalize_stream_url(video_source_path)

                with st.spinner("Connecting to camera stream..."):
                    if source_type == "Upload Video":
                        capture = cv2.VideoCapture(video_source_path)
                    else:
                        # Use threaded, bufferless fast capture for live streams (IP Webcam, RTSP, DroidCam)
                        capture = FastLiveCapture(video_source_path, max_width=640)

                if not capture.isOpened():
                    st.error(
                        f"❌ **Could not connect to camera/stream at:** `{video_source_path}`\n\n"
                        "**Troubleshooting Checklist:**\n"
                        "1. **Check IP Webcam on phone:** Is the server started? (Scroll down and tap **'Start server'** at bottom of the app).\n"
                        "2. **Check Wi-Fi Network:** Both your phone and laptop/PC must be connected to the **same Wi-Fi or phone mobile hotspot**.\n"
                        "3. **Check Stream URL:** IP Webcam usually streams at `http://<phone_ip>:8080/video`. (e.g. `http://192.168.1.100:8080/video`).\n"
                        "4. **Zero-App Alternative:** You can also switch to **`🌐 Instant Phone Browser (Zero Apps!)`** in the sidebar to stream directly from Chrome/Safari without any app!"
                    )
                    st.session_state["video_process_allowed"] = False
                    st.stop()

            frame_display = st.empty()
            status_display = st.empty()
            active_cam_label = "Mobile Live Video" if is_phone_browser else selected_camera.get("name", "Camera")
            status_display.info(f"🎥 Surveillance active ({source_type}) | 📍 Camera GPS: {camera_coords[0]:.6f}, {camera_coords[1]:.6f} ({active_cam_label})")
            progress_bar = st.progress(0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if (capture and source_type == "Upload Video") else 0
            frame_index = 0
            st.session_state["alert_cooldown_map"] = st.session_state.get("alert_cooldown_map", {})

            phone_mgr = PhoneCameraManager.get_instance(8088) if is_phone_browser else None
            last_annotated_frame = None
            last_detections = []

            while (is_phone_browser or (capture and capture.isOpened())):
                if not st.session_state.get("video_process_allowed"):
                    break

                if is_phone_browser:
                    frame = phone_mgr.get_latest_frame()
                    if frame is None:
                        status_display.warning(f"⏳ Waiting for phone camera stream... Open [{phone_mgr.get_browser_stream_url()}]({phone_mgr.get_browser_stream_url()}) on your phone and tap 'Start Camera'.")
                        time.sleep(0.2)
                        continue
                    success = True
                    # Real-time update from phone's live GPS if transmitting
                    live_phone_loc = phone_mgr.get_phone_location()
                    if live_phone_loc:
                        camera_coords = live_phone_loc
                else:
                    if source_type == "Upload Video" and frame_skip > 1:
                        for _ in range(frame_skip - 1):
                            capture.grab()
                            frame_index += 1

                    success, frame = capture.read()
                    if not success:
                        if source_type != "Upload Video":
                            time.sleep(0.02)
                            continue
                        break

                # Optimize frame resolution for high-speed CPU inference (max 640px width)
                if frame is not None and frame.shape[1] > 640:
                    h = int(frame.shape[0] * (640 / frame.shape[1]))
                    frame = cv2.resize(frame, (640, h), interpolation=cv2.INTER_LINEAR)

                # Process AI detections using frame_skip cadence for smooth high-speed streaming
                should_run_detection = (frame_index % frame_skip == 0)
                if should_run_detection:
                    annotated_frame, detections = st.session_state["animal_detector"].process_video_frame(
                        frame, detect_only_dangerous=detect_only_dangerous, min_confidence=float(min_confidence)
                    )
                    last_annotated_frame = annotated_frame
                    last_detections = detections
                else:
                    detections = last_detections
                    annotated_frame = frame if last_annotated_frame is None else last_annotated_frame
                debug_messages = []
                if detections:
                    risk_messages = []
                    highest_risk = "LOW"
                    for animal_name, confidence in detections:
                        # Strictly enforce minimum confidence threshold
                        if confidence < min_confidence:
                            continue

                        if animal_name in st.session_state["video_logged_animals"]:
                            continue

                        distance_km = calculate_distance(camera_coords, user_coords)
                        risk = evaluate_risk(animal_name, distance_km)

                        if debug_mode:
                            debug_messages.append(
                                {
                                    "animal": animal_name,
                                    "distance_km": distance_km,
                                    "risk": risk,
                                }
                            )

                        log_detection(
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

                        should_alert = True
                        if should_alert and alert_allowed:
                            if debug_mode:
                                st.success("DEBUG: Alert Skipped")
                                alert_result = {"status": "skipped", "message": "DEBUG: Alert Skipped"}
                                st.write(alert_result)
                            else:
                                users = get_all_users()
                                firebase_users = st.session_state["alert_manager"].get_firebase_users()
                                existing_emails = {u.get("email") for u in users if u.get("email")}
                                combined_users = users.copy()
                                for fb_u in firebase_users:
                                    if fb_u.get("email") not in existing_emails and fb_u.get("email") != "Unknown":
                                        combined_users.append({
                                            "username": fb_u.get("email").split("@")[0],
                                            "email": fb_u.get("email"),
                                            "phone": fb_u.get("phone") if fb_u.get("phone") != "Not Provided" else None,
                                        })
                                alert_result = st.session_state["alert_manager"].send_alert(
                                    risk_level=risk["risk_level"],
                                    animal_name=animal_name,
                                    distance_km=distance_km,
                                    camera_id=selected_camera["id"],
                                    users=combined_users,
                                    detect_only_dangerous=detect_only_dangerous,
                                    confidence=confidence
                                )
                            st.session_state["alert_cooldown_map"][animal_name] = now
                        elif should_alert:
                            alert_result = {"status": "suppressed", "message": "Alert suppressed by cooldown."}
                        else:
                            alert_result = {"status": "logged", "message": "Low risk logged."}

                        risk_messages.append(
                            f"{animal_name.title()} ({confidence:.2f}) - {risk['risk_level']} - {risk['reason']}"
                        )
                        if alert_result.get("twilio_statuses"):
                            risk_messages.append(f"Phone Alert: {', '.join(alert_result['twilio_statuses'])}")
                        elif alert_result.get("status") not in {"sent", "logged"}:
                            risk_messages.append(f"Alert status: {alert_result.get('status')}")

                    banner_color = "#ffcccc" if highest_risk == "HIGH" else "#ccffcc"
                    banner_html = (
                        f"<div style='padding:14px; background-color:{banner_color}; border-radius:8px; margin-bottom: 15px;'>"
                        f"<strong>Current Frame Risk:</strong> {highest_risk} <br> {'<br>'.join(risk_messages)}"
                        f"</div>"
                    )
                    status_display.markdown(banner_html, unsafe_allow_html=True)
                    st.session_state["last_alert_html"] = banner_html
                else:
                    status_display.info("No animal detections in the current frame.")
                    st.session_state["last_alert_html"] = ""

                if debug_mode and debug_messages:
                    debug_display.write(debug_messages)
                else:
                    debug_display.empty()

                frame_display.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", width='stretch')
                frame_index += 1
                if frame_count > 0:
                    progress_bar.progress(min(frame_index / frame_count, 1.0))

            if capture is not None:
                capture.release()
            st.success("Surveillance stream stopped.")
            st.session_state["video_process_allowed"] = False
            st.session_state["video_logged_animals"] = []
            st.rerun()
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
        finally:
            if temp_path:
                try:
                    Path(temp_path).unlink()
                except Exception:
                    pass
    # Training handling placed here so the app remains responsive while other tabs used.
    if start_training:
        # Basic validation
        if not train_data_yaml:
            st.sidebar.error("Please provide a path to data.yaml for training.")
        else:
            st.sidebar.info("Starting training — this may take a long time. Check logs below.")
            with st.spinner("Training model... this may take several minutes/hours depending on dataset and settings"):
                try:
                    best_path = train_yolov8(
                        data_yaml=train_data_yaml,
                        epochs=int(train_epochs),
                        imgsz=int(train_imgsz),
                        batch=int(train_batch),
                        base_model=model_path,
                    )
                    st.sidebar.success(f"Training finished. Best weights at: {best_path}")
                    training_output.write(f"Training finished. Best weights: {best_path}")
                    # Optionally update current model to use trained weights
                    try:
                        st.session_state["animal_detector"] = load_animal_detector(model_path=best_path)
                        st.session_state["animal_detector_model_path"] = best_path
                        st.sidebar.info("Loaded the newly trained model for inference.")
                    except Exception:
                        st.sidebar.warning("Could not auto-load the trained model. You can set the model path manually.")
                except Exception as exc:
                    st.sidebar.error(f"Training failed: {exc}")
    elif current_source_id is not None:
        st.info("Video source selected. Click 'Start Surveillance' to begin.")
    else:
        st.info("Select a video source to start frame-by-frame detection.")

with tabs[1]:
    st.subheader("Detection History & Logs")
    if st.button("Delete All Records"):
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
        if st.button("Reload Users 🔄", width="stretch"):
            st.rerun()
    with col3:
        if st.button("Sync Mobile 📥", width="stretch", help="Import all Firebase mobile users into registered users"):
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

with tabs[3]:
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
