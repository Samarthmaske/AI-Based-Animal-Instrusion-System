import time
import numpy as np
import cv2
import pytest
from src.phone_stream import SurveillanceStreamBroadcaster, PhoneCameraManager, FastLiveCapture


def test_surveillance_stream_broadcaster_singleton_and_broadcast():
    broadcaster = SurveillanceStreamBroadcaster.get_instance()
    assert broadcaster is not None
    assert SurveillanceStreamBroadcaster.get_instance() is broadcaster

    # Broadcaster initializes with a standby frame
    latest = broadcaster.get_latest_frame()
    assert latest is not None
    assert isinstance(latest, bytes)
    assert len(latest) > 0

    seq_before = broadcaster.frame_seq
    # Broadcast a dummy frame
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode('.jpg', test_img)
    broadcaster.broadcast_frame(buf.tobytes())

    assert broadcaster.frame_seq > seq_before
    assert broadcaster.get_latest_frame() == buf.tobytes()


def test_phone_camera_manager_broadcast():
    mgr = PhoneCameraManager.get_instance(8088)
    assert mgr is not None

    test_img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    _, buf = cv2.imencode('.jpg', test_img)
    mgr.broadcast_surveillance_frame(buf.tobytes())

    broadcaster = SurveillanceStreamBroadcaster.get_instance()
    assert broadcaster.get_latest_frame() == buf.tobytes()


def test_fast_live_capture_properties():
    # Test on a dummy path or closed capture
    cap = FastLiveCapture("non_existent_stream.mp4")
    assert not cap.isOpened()
    success, frame = cap.read()
    assert not success
    assert frame is None

    # Test read_new on closed stream
    success, frame, seq = cap.read_new(0, timeout=0.01)
    assert not success
    assert frame is None
    assert seq == 0
    assert cap.get_fps() == 30.0
    cap.release()


def test_fast_live_capture_queue_buffering():
    cap = FastLiveCapture("non_existent_stream.mp4")
    # Manually simulate opened state with queued frames
    cap.is_opened = True
    f1 = np.ones((50, 50, 3), dtype=np.uint8) * 10
    f2 = np.ones((50, 50, 3), dtype=np.uint8) * 20
    cap.latest_frame = f2
    cap.frame_queue.append(f1)
    cap.frame_queue.append(f2)
    cap._frame_seq = 2

    # Read first queued frame
    ret, frame, seq = cap.read_new(0, timeout=0.01)
    assert ret
    assert np.all(frame == 10)

    # Read second queued frame
    ret, frame, seq = cap.read_new(1, timeout=0.01)
    assert ret
    assert np.all(frame == 20)

    # Queue is now empty, read_new falls back to latest_frame to prevent stalling
    ret, frame, seq = cap.read_new(2, timeout=0.01)
    assert ret
    assert np.all(frame == 20)

    cap.release()


def test_fast_live_capture_device_camera_index():
    # Verify initializing FastLiveCapture with integer device camera index (e.g. 0)
    cap = FastLiveCapture(0)
    # Check that cap is initialized (on systems with webcam it opens; on headless it safely defaults)
    assert hasattr(cap, "is_opened")
    assert hasattr(cap, "get_fps")
    assert cap.get_fps() >= 10.0
    cap.release()


