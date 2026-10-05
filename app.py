import time
import tempfile
from pathlib import Path

import cv2
import streamlit as st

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


@st.cache_resource
def load_animal_detector(model_path: str = "yolov8n.pt"):
    return AnimalDetector(model_path=model_path)


st.set_page_config(page_title="Animal Intrusion Detection", layout="wide")
init_db()

st.sidebar.header("System Controls")
if st.sidebar.button("🔄 Clear Cache & Reload App", use_container_width=True):
    st.cache_resource.clear()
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

st.sidebar.header("Camera & Location")
camera_names = [f"{camera['name']} ({camera['latitude']}, {camera['longitude']})" for camera in CAMERA_LOCATIONS]
selected_camera_idx = st.sidebar.selectbox(
    "Select Camera Location",
    list(range(len(CAMERA_LOCATIONS))),
    format_func=lambda i: camera_names[i],
)
selected_camera = CAMERA_LOCATIONS[selected_camera_idx]
camera_coords = (selected_camera["latitude"], selected_camera["longitude"])

st.sidebar.markdown("---")
st.sidebar.subheader("User GPS Coordinates")
user_latitude = st.sidebar.number_input("Latitude", value=12.9715987, format="%.6f")
user_longitude = st.sidebar.number_input("Longitude", value=77.5945660, format="%.6f")
user_coords = (user_latitude, user_longitude)

st.sidebar.markdown("---")
model_path = st.sidebar.text_area("YOLO Model Path", value="yolov8n.pt", height=100)
st.sidebar.caption("Use a custom YOLO model if you need wildlife classes such as tiger, lion, or elephant.")
if "animal_detector_model_path" not in st.session_state or st.session_state["animal_detector_model_path"] != model_path:
    import os
    # Split by comma and check if at least one file exists or is the default
    paths = [p.strip() for p in model_path.split(",")]
    missing = [p for p in paths if not os.path.exists(p) and p != "yolov8n.pt"]
    
    if missing:
        st.sidebar.error(f"Model file(s) not found: {', '.join(missing)}. Defaulting to yolov8n.pt")
        fallback_path = "yolov8n.pt"
        st.session_state["animal_detector"] = load_animal_detector(model_path=fallback_path)
        st.session_state["animal_detector_model_path"] = fallback_path
    else:
        st.session_state["animal_detector"] = load_animal_detector(model_path=model_path)
        st.session_state["animal_detector_model_path"] = model_path

st.sidebar.markdown("---")
st.sidebar.subheader("Video Source")
source_type = st.sidebar.radio("Select Video Source", ["Upload Video", "YouTube Stream", "Webcam / IP Camera"])

video_file = None
youtube_url = ""
camera_stream = ""

if source_type == "Upload Video":
    video_file = st.sidebar.file_uploader("Upload Surveillance Video", type=["mp4", "avi"])
elif source_type == "YouTube Stream":
    youtube_url = st.sidebar.text_input("YouTube Video/Live URL")
elif source_type == "Webcam / IP Camera":
    camera_stream = st.sidebar.text_input("RTSP/HTTP URL or Device ID (e.g., 0)", value="0")
    st.sidebar.caption("Use '0' for local webcam, or RTSP/HTTP URL for IP Camera.")

is_processing = st.session_state.get("video_process_allowed", False)
if is_processing:
    if st.sidebar.button("Stop Surveillance 🛑"):
        st.session_state["video_process_allowed"] = False
        st.rerun()
else:
    if st.sidebar.button("Start Surveillance ▶️"):
        st.session_state["video_process_allowed"] = True
        st.session_state["video_logged_animals"] = []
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
min_confidence = st.sidebar.slider("Minimum Confidence Threshold", min_value=0.1, max_value=1.0, value=0.70, step=0.05)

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
        debug_display = st.empty()
        try:
            if source_type == "Upload Video" and video_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video_file.name).suffix) as tmp_file:
                    tmp_file.write(video_file.read())
                    temp_path = tmp_file.name
                video_source_path = temp_path
            elif source_type == "YouTube Stream" and youtube_url:
                with st.spinner("Extracting YouTube stream..."):
                    import yt_dlp
                    ydl_opts = {'format': 'bestvideo/best', 'quiet': True}
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info_dict = ydl.extract_info(youtube_url, download=False)
                        video_source_path = info_dict.get('url', None)
            elif source_type == "Webcam / IP Camera" and camera_stream:
                if camera_stream.isdigit():
                    video_source_path = int(camera_stream)
                else:
                    video_source_path = camera_stream
            
            if video_source_path is None:
                st.warning("Please provide a valid video source.")
                st.stop()

            capture = cv2.VideoCapture(video_source_path)
            
            # Reduce internal buffer to avoid lag on live streams
            if source_type != "Upload Video":
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            frame_display = st.empty()
            status_display = st.empty()
            progress_bar = st.progress(0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frame_index = 0
            st.session_state["alert_cooldown_map"] = st.session_state.get("alert_cooldown_map", {})

            while capture.isOpened():
                # Skip frames for live sources to keep up with real-time
                if source_type != "Upload Video":
                    for _ in range(4):
                        capture.grab()

                success, frame = capture.read()
                if not success:
                    break

                annotated_frame, detections = st.session_state["animal_detector"].process_video_frame(frame, detect_only_dangerous, min_confidence)
                debug_messages = []
                if detections:
                    risk_messages = []
                    highest_risk = "LOW"
                    for animal_name, confidence in detections:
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
                            camera_loc=f"{camera_coords[0]}, {camera_coords[1]}",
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
                                    detect_only_dangerous=detect_only_dangerous
                                )
                            st.session_state["alert_cooldown_map"][animal_name] = now
                        elif should_alert:
                            alert_result = {"status": "suppressed", "message": "Alert suppressed by cooldown."}
                        else:
                            alert_result = {"status": "logged", "message": "Low risk logged."}

                        risk_messages.append(
                            f"{animal_name.title()} ({confidence:.2f}) - {risk['risk_level']} - {risk['reason']}"
                        )
                        if alert_result["status"] not in {"sent", "logged"}:
                            risk_messages.append(f"Alert status: {alert_result['status']}")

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

                frame_display.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                frame_index += 1
                if frame_count > 0:
                    progress_bar.progress(min(frame_index / frame_count, 1.0))

            capture.release()
            st.success("Video processing completed.")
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
    col1, col2 = st.columns([0.8, 0.2])
    with col1:
        st.subheader("Registered Users")
    with col2:
        if st.button("Reload Users 🔄", use_container_width=True):
            st.rerun()
    users = get_all_users()
    if users:
        # Display users without showing passwords
        display_users = [{"ID": u["id"], "Username": u["username"], "Phone": u["phone"], "Email": u["email"]} for u in users]
        st.dataframe(display_users, use_container_width=True)
        
        st.markdown("---")
        st.subheader("Edit User")
        user_to_edit = st.selectbox("Select User to Edit", users, format_func=lambda u: f"{u['id']} - {u['username']}")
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
        st.info("No users registered yet.")

    st.markdown("---")
    st.subheader("Mobile App Users (Firebase)")
    firebase_users = st.session_state["alert_manager"].get_firebase_users()
    if firebase_users:
        st.dataframe(firebase_users, use_container_width=True)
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
