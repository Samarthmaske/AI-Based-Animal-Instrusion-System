import io
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from collections import deque
import cv2
import numpy as np


def get_local_ip() -> str:
    """Retrieve the primary local IPv4 address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <title>Wildlife AI - Phone Camera Streamer</title>
  <style>
    body {
      margin: 0; padding: 0; background: #0e1117; color: #fff;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      min-height: 100vh; text-align: center;
    }
    .header { padding: 16px; width: 100%; box-sizing: border-box; }
    h1 { font-size: 22px; margin: 0 0 6px 0; color: #00d26a; }
    p { font-size: 13px; color: #aaa; margin: 0; }
    .video-container {
      position: relative; width: 92%; max-width: 480px; aspect-ratio: 4/3;
      background: #000; border-radius: 12px; overflow: hidden;
      box-shadow: 0 8px 24px rgba(0,0,0,0.6); border: 2px solid #262730;
    }
    video { width: 100%; height: 100%; object-fit: cover; }
    .status-badge {
      position: absolute; top: 12px; left: 12px;
      background: rgba(0,0,0,0.7); backdrop-filter: blur(4px);
      padding: 6px 12px; border-radius: 20px; font-size: 12px;
      font-weight: 600; display: flex; align-items: center; gap: 6px;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: #ff4b4b; }
    .dot.active { background: #00d26a; animation: pulse 1.5s infinite; }
    @keyframes pulse { 0% { opacity: 0.4; } 50% { opacity: 1; } 100% { opacity: 0.4; } }
    .controls { margin-top: 16px; display: flex; gap: 10px; }
    button {
      padding: 12px 20px; border: none; border-radius: 8px;
      font-size: 14px; font-weight: 600; cursor: pointer; transition: all 0.2s;
    }
    .btn-primary { background: #00d26a; color: #000; }
    .btn-secondary { background: #262730; color: #fff; border: 1px solid #444; }
    .btn-snap { background: #3b82f6; color: #fff; }
    .error-box {
      margin-top: 14px; max-width: 460px; background: rgba(239, 68, 68, 0.15);
      border: 1px solid #ef4444; border-radius: 8px; padding: 12px;
      font-size: 13px; text-align: left; display: none;
    }
    .info-list { margin: 6px 0 0 16px; padding: 0; }
  </style>
</head>
<body>
  <div class="header">
    <h1>📡 Live Wildlife Surveillance</h1>
    <p>Broadcasting Phone Camera wirelessly to AI Intrusion Server</p>
  </div>
  <div class="video-container">
    <video id="webcam" autoplay playsinline muted></video>
    <div class="status-badge">
      <div id="dot" class="dot"></div>
      <span id="statusText">Ready to Stream</span>
    </div>
  </div>
  <div class="controls">
    <button id="toggleBtn" class="btn-primary" onclick="toggleStream()">Start Camera</button>
    <button class="btn-secondary" onclick="switchCamera()">🔄 Flip</button>
    <button class="btn-snap" onclick="document.getElementById('snapInput').click()">📸 Snap Photo</button>
    <input type="file" id="snapInput" accept="image/*" capture="environment" style="display:none;" onchange="uploadSnap(event)">
  </div>
  <div id="gpsInfo" style="font-size: 12px; color: #60a5fa; margin-top: 10px; font-weight: 500;">📍 Syncing Mobile GPS...</div>
  <div id="errorBox" class="error-box">
    <b>⚠️ Browser Camera Restriction:</b>
    <p style="margin: 4px 0;">Mobile Chrome/Safari restricts live video streaming over plain HTTP. To resolve:</p>
    <ul class="info-list">
      <li><b>Option 1:</b> Tap <b>"📸 Snap Photo"</b> above to snap and send photos instantly!</li>
      <li><b>Option 2:</b> In Chrome URL bar, open <code>chrome://flags/#unsafely-treat-insecure-origin-as-secure</code>, paste this URL, set to <b>Enabled</b>, and restart Chrome.</li>
      <li><b>Option 3:</b> Use free <b>IP Webcam</b> or <b>DroidCam</b> app on your phone and connect via the Stream URL option in the dashboard!</li>
    </ul>
  </div>
  <canvas id="captureCanvas" style="display:none;"></canvas>

  <script>
    let stream = null;
    let isStreaming = false;
    let currentFacing = 'environment';
    let phoneLat = null;
    let phoneLon = null;
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('captureCanvas');
    const dot = document.getElementById('dot');
    const statusText = document.getElementById('statusText');
    const toggleBtn = document.getElementById('toggleBtn');
    const errorBox = document.getElementById('errorBox');
    let intervalId = null;

    function syncGPS() {
      if ("geolocation" in navigator) {
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            phoneLat = pos.coords.latitude;
            phoneLon = pos.coords.longitude;
            const gpsEl = document.getElementById('gpsInfo');
            if (gpsEl) gpsEl.innerText = `📍 GPS Synced: ${phoneLat.toFixed(6)}, ${phoneLon.toFixed(6)}`;
            fetch('/update_location', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ latitude: phoneLat, longitude: phoneLon })
            }).catch(e => console.error(e));
          },
          (err) => {
            const gpsEl = document.getElementById('gpsInfo');
            if (gpsEl) gpsEl.innerText = '📍 GPS: Please allow location access';
          },
          { enableHighAccuracy: true, timeout: 8000, maximumAge: 10000 }
        );
      }
    }
    syncGPS();
    setInterval(syncGPS, 10000);

    async function startCamera() {
      try {
        syncGPS();
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error('navigator.mediaDevices.getUserMedia is not supported on this origin');
        }
        if (stream) { stream.getTracks().forEach(t => t.stop()); }
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: currentFacing }, width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false
        });
        video.srcObject = stream;
        await video.play();
        isStreaming = true;
        dot.classList.add('active');
        statusText.innerText = '🔴 Streaming Live (AI Active)';
        toggleBtn.innerText = 'Stop Camera';
        toggleBtn.style.background = '#ff4b4b';
        toggleBtn.style.color = '#fff';
        errorBox.style.display = 'none';

        if (intervalId) clearInterval(intervalId);
        intervalId = setInterval(uploadFrame, 120);
      } catch (err) {
        statusText.innerText = 'Camera Blocked by Browser';
        errorBox.style.display = 'block';
      }
    }

    function stopCamera() {
      if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
      if (intervalId) clearInterval(intervalId);
      isStreaming = false;
      dot.classList.remove('active');
      statusText.innerText = 'Stream Stopped';
      toggleBtn.innerText = 'Start Camera';
      toggleBtn.style.background = '#00d26a';
      toggleBtn.style.color = '#000';
    }

    function toggleStream() {
      if (isStreaming) { stopCamera(); } else { startCamera(); }
    }

    async function switchCamera() {
      currentFacing = currentFacing === 'environment' ? 'user' : 'environment';
      if (isStreaming) { await startCamera(); }
    }

    function uploadFrame() {
      if (!isStreaming || video.videoWidth === 0) return;
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(blob => {
        if (!blob) return;
        const headers = { 'Content-Type': 'image/jpeg' };
        if (phoneLat !== null && phoneLon !== null) {
          headers['X-Latitude'] = String(phoneLat);
          headers['X-Longitude'] = String(phoneLon);
        }
        fetch('/upload_frame', {
          method: 'POST',
          body: blob,
          headers: headers
        }).catch(e => console.error(e));
      }, 'image/jpeg', 0.65);
    }

    function uploadSnap(event) {
      const file = event.target.files && event.target.files[0];
      if (!file) return;
      syncGPS();
      statusText.innerText = '📤 Sending photo to AI...';
      dot.classList.add('active');
      const headers = { 'Content-Type': 'image/jpeg' };
      if (phoneLat !== null && phoneLon !== null) {
        headers['X-Latitude'] = String(phoneLat);
        headers['X-Longitude'] = String(phoneLon);
      }
      fetch('/upload_frame', {
        method: 'POST',
        body: file,
        headers: headers
      }).then(() => {
        statusText.innerText = '✅ Photo analyzed by AI!';
        setTimeout(() => {
          if (!isStreaming) dot.classList.remove('active');
        }, 1500);
      }).catch(e => {
        alert('Upload failed: ' + e);
      });
    }
  </script>
</body>
</html>
"""


class SurveillanceStreamBroadcaster:
    """High-performance thread-safe MJPEG frame broadcaster.

    Distributes live annotated surveillance frames to all connected browser HTTP clients
    with hardware-accelerated multipart/x-mixed-replace streaming, completely bypassing
    Streamlit WebSocket re-render latency and delivering rock-solid 60 FPS playback.
    """
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self._cond = threading.Condition()
        self._latest_jpeg = None
        self._frame_seq = 0
        self._active_clients = 0
        self._init_standby_frame()

    def _init_standby_frame(self):
        try:
            from src.video_player_overlay import generate_standby_frame
            standby = generate_standby_frame(width=640, height=360, camera_name="Surveillance Ready")
            _, buf = cv2.imencode('.jpg', standby, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self._latest_jpeg = buf.tobytes()
        except Exception:
            dark = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(dark, "SURVEILLANCE STANDBY", (140, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 200, 100), 2)
            _, buf = cv2.imencode('.jpg', dark, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self._latest_jpeg = buf.tobytes()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = SurveillanceStreamBroadcaster()
            return cls._instance

    def broadcast_frame(self, jpeg_bytes: bytes):
        if not jpeg_bytes:
            return
        with self._cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._cond.notify_all()

    def get_latest_frame(self) -> bytes:
        with self._cond:
            return self._latest_jpeg

    @property
    def frame_seq(self) -> int:
        with self._cond:
            return self._frame_seq


class PhoneCameraManager:
    """Manages wireless browser camera streaming from mobile devices and surveillance broadcasting."""
    _instance = None
    _lock = threading.Lock()

    def __init__(self, port: int = 8088):
        self.port = port
        self.latest_frame = None
        self.latest_frame_time = 0.0
        self.phone_latitude = None
        self.phone_longitude = None
        self.phone_loc_time = 0.0
        self.is_connected = False
        self.server = None
        self.server_thread = None

    @classmethod
    def get_instance(cls, port: int = 8088):
        with cls._lock:
            if cls._instance is None:
                cls._instance = PhoneCameraManager(port)
                cls._instance.start()
            return cls._instance

    def broadcast_surveillance_frame(self, jpeg_bytes: bytes):
        """Push annotated frame directly to browser MJPEG clients at 60 FPS."""
        SurveillanceStreamBroadcaster.get_instance().broadcast_frame(jpeg_bytes)

    def start(self):
        if self.server_thread and self.server_thread.is_alive():
            return

        manager = self

        class RequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass  # Suppress HTTP server console clutter

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "*")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.end_headers()

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/?"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(HTML_PAGE.encode("utf-8"))
                elif self.path == "/status":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    connected = (time.time() - manager.latest_frame_time) < 3.0
                    self.wfile.write(f'{{"connected": {str(connected).lower()}}}'.encode("utf-8"))
                elif self.path == "/gps":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    loc = manager.get_phone_location()
                    if loc:
                        self.wfile.write(f'{{"latitude": {loc[0]}, "longitude": {loc[1]}}}'.encode("utf-8"))
                    else:
                        self.wfile.write(b'{"latitude": null, "longitude": null}')
                elif self.path.startswith("/surveillance_feed") or self.path.startswith("/live_surveillance"):
                    broadcaster = SurveillanceStreamBroadcaster.get_instance()
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, pre-check=0, post-check=0, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Expires", "0")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Private-Network", "true")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "*")
                    self.end_headers()

                    last_seq = -1
                    with broadcaster._lock:
                        broadcaster._active_clients += 1
                    try:
                        while True:
                            with broadcaster._cond:
                                if broadcaster._frame_seq == last_seq or broadcaster._latest_jpeg is None:
                                    broadcaster._cond.wait(timeout=0.5)
                                frame_data = broadcaster._latest_jpeg
                                cur_seq = broadcaster._frame_seq

                            if frame_data is not None and cur_seq != last_seq:
                                last_seq = cur_seq
                                try:
                                    self.wfile.write(b"--frame\r\n")
                                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                                    self.wfile.write(f"Content-Length: {len(frame_data)}\r\n\r\n".encode("ascii"))
                                    self.wfile.write(frame_data)
                                    self.wfile.write(b"\r\n")
                                    self.wfile.flush()
                                except (BrokenPipeError, ConnectionResetError, OSError):
                                    break
                            elif frame_data is None:
                                time.sleep(0.03)
                    finally:
                        with broadcaster._lock:
                            broadcaster._active_clients = max(0, broadcaster._active_clients - 1)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/upload_frame":
                    content_length = int(self.headers.get("Content-Length", 0))
                    lat_h = self.headers.get("X-Latitude")
                    lon_h = self.headers.get("X-Longitude")
                    if lat_h and lon_h:
                        try:
                            manager.phone_latitude = float(lat_h)
                            manager.phone_longitude = float(lon_h)
                            manager.phone_loc_time = time.time()
                        except (ValueError, TypeError):
                            pass

                    if content_length > 0:
                        raw_bytes = self.rfile.read(content_length)
                        nparr = np.frombuffer(raw_bytes, np.uint8)
                        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            manager.latest_frame = frame
                            manager.latest_frame_time = time.time()
                            manager.is_connected = True
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"OK")
                elif self.path == "/update_location":
                    content_length = int(self.headers.get("Content-Length", 0))
                    if content_length > 0:
                        try:
                            body = self.rfile.read(content_length).decode("utf-8")
                            data = json.loads(body)
                            manager.phone_latitude = float(data.get("latitude"))
                            manager.phone_longitude = float(data.get("longitude"))
                            manager.phone_loc_time = time.time()
                        except Exception:
                            pass
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"OK")
                else:
                    self.send_response(404)
                    self.end_headers()

        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", self.port), RequestHandler)
            self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.server_thread.start()
            print(f"Phone stream server running at http://0.0.0.0:{self.port}")
        except Exception as e:
            print(f"Could not bind phone stream server on port {self.port}: {e}")

    def get_latest_frame(self):
        """Return the latest frame if received within the last 3 seconds."""
        if self.latest_frame is not None and (time.time() - self.latest_frame_time) < 3.0:
            return self.latest_frame.copy()
        return None

    def get_phone_location(self):
        """Return tuple (lat, lon) if received from phone within last 10 minutes, else None."""
        if self.phone_latitude is not None and self.phone_longitude is not None:
            if (time.time() - self.phone_loc_time) < 600.0:
                return (self.phone_latitude, self.phone_longitude)
        return None

    def has_active_stream(self) -> bool:
        return (time.time() - self.latest_frame_time) < 3.0

    def get_browser_stream_url(self) -> str:
        ip = get_local_ip()
        return f"http://{ip}:{self.port}"


class FastLiveCapture:
    """Threaded camera capture that eliminates network latency, buffer bloat, and blocking I/O."""

    def __init__(self, src, max_width: int = 640):
        self.src = src
        self.max_width = max_width
        self.stopped = False
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        is_net = isinstance(src, str) and (src.startswith("http://") or src.startswith("https://") or src.startswith("rtsp://"))
        self.frame_queue = deque(maxlen=45 if is_net else 2)
        self.latest_frame = None
        self.frame = None
        self._frame_seq = 0
        self.is_opened = False
        self.is_snapshot = False
        self.snapshot_url = None

        if isinstance(src, str) and (src.endswith("/shot.jpg") or src.endswith("/photo.jpg")):
            self.is_snapshot = True
            self.snapshot_url = src
            self.is_opened = True
            self.thread = threading.Thread(target=self._snapshot_worker, daemon=True)
            self.thread.start()
        else:
            if isinstance(src, str) and (src.startswith("http://") or src.startswith("https://") or src.startswith("rtsp://")):
                import os
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "analyzeduration;1000000|probesize;1000000|reconnect;1|reconnect_streamed;1|reconnect_delay_max;3|http_persistent;1|buffer_size;1048576"
                self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            elif isinstance(src, int) and sys.platform == "win32":
                self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(src)
            else:
                self.cap = cv2.VideoCapture(src)

            # Enable hardware MJPG format and drop internal buffer for physical webcams
            if isinstance(src, int):
                try:
                    self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self.cap.set(cv2.CAP_PROP_FPS, 30)
                except Exception:
                    pass
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self.is_opened = self.cap.isOpened()
            if not self.is_opened and isinstance(src, str) and (src.startswith("http://") or src.startswith("https://")):
                time.sleep(0.4)
                self.cap = cv2.VideoCapture(src)
                self.is_opened = self.cap.isOpened()
            self.fps = 30.0
            if self.is_opened:
                try:
                    f = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
                    if 10.0 <= f <= 120.0:
                        self.fps = f
                except Exception:
                    self.fps = 30.0
                self.thread = threading.Thread(target=self._video_worker, daemon=True)
                self.thread.start()
            elif isinstance(src, str) and ":8080" in src:
                self.snapshot_url = src.replace("/video", "/shot.jpg").replace("/videofeed", "/shot.jpg")
                self.is_snapshot = True
                self.is_opened = True
                self.thread = threading.Thread(target=self._snapshot_worker, daemon=True)
                self.thread.start()

    def get_fps(self) -> float:
        """Return the stream or video's native framerate."""
        return getattr(self, "fps", 30.0)

    def _resize(self, frame):
        if frame is not None and self.max_width and frame.shape[1] > self.max_width:
            h = int(frame.shape[0] * (self.max_width / frame.shape[1]))
            return cv2.resize(frame, (self.max_width, h), interpolation=cv2.INTER_LINEAR)
        return frame

    def _video_worker(self):
        target_dt = 1.0 / max(10.0, min(120.0, getattr(self, "fps", 30.0)))
        while not self.stopped:
            grabbed, frame = self.cap.read()
            if not grabbed:
                time.sleep(0.005)
                continue
            frame = self._resize(frame)
            with self.lock:
                self.latest_frame = frame
                self.frame = frame
                self.frame_queue.append(frame)
                self._frame_seq += 1
            self.new_frame_event.set()

            time.sleep(0.001)

    def _snapshot_worker(self):
        import urllib.request
        while not self.stopped:
            try:
                req = urllib.request.urlopen(self.snapshot_url, timeout=1.0)
                arr = np.frombuffer(req.read(), dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    frame = self._resize(frame)
                    with self.lock:
                        self.latest_frame = frame
                        self.frame = frame
                        self.frame_queue.append(frame)
                        self._frame_seq += 1
                    self.new_frame_event.set()
            except Exception:
                time.sleep(0.05)
            time.sleep(0.02)

    def read(self):
        """Standard backwards-compatible read for OpenCV interface."""
        with self.lock:
            if self.frame_queue:
                return True, self.frame_queue.popleft()
            if self.latest_frame is not None:
                return True, self.latest_frame
            return False, None

    def read_new(self, last_seq: int, timeout: float = 0.04):
        """Wait for and return a new frame if available since last_seq.
        
        Eliminates duplicate frame polling and delivers frames immediately upon camera arrival.
        """
        if not self.is_opened:
            return False, None, last_seq

        with self.lock:
            if self.frame_queue:
                return True, self.frame_queue.popleft(), self._frame_seq
            if self._frame_seq != last_seq and self.latest_frame is not None:
                return True, self.latest_frame, self._frame_seq

        self.new_frame_event.clear()
        if self.new_frame_event.wait(timeout=timeout):
            with self.lock:
                if self.frame_queue:
                    return True, self.frame_queue.popleft(), self._frame_seq
                if self._frame_seq != last_seq and self.latest_frame is not None:
                    return True, self.latest_frame, self._frame_seq

        with self.lock:
            if self.latest_frame is not None:
                return True, self.latest_frame, self._frame_seq
        return False, None, last_seq

    @property
    def frame_seq(self) -> int:
        with self.lock:
            return self._frame_seq

    def isOpened(self):
        return self.is_opened

    def release(self):
        self.stopped = True
        self.new_frame_event.set()
        if hasattr(self, "cap"):
            try:
                self.cap.release()
            except Exception:
                pass

