import sys
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

# Ensure the ultralytics package can be mocked if not installed
if "ultralytics" not in sys.modules:
    ultralytics_mock = MagicMock()
    ultralytics_mock.YOLO = MagicMock()
    sys.modules["ultralytics"] = ultralytics_mock

from src.detector import AnimalDetector


def test_process_video_frame_no_detections():
    blank_frame = np.zeros((640, 640, 3), dtype=np.uint8)

    with patch("src.detector.YOLO") as mock_yolo:
        model_mock = MagicMock()
        model_mock.return_value = []
        model_mock.names = {}
        mock_yolo.return_value = model_mock

        detector = AnimalDetector(model_path="yolov8n.pt")
        annotated_frame, detections = detector.process_video_frame(blank_frame)

    assert isinstance(annotated_frame, np.ndarray)
    assert annotated_frame.shape == blank_frame.shape
    assert np.array_equal(annotated_frame, blank_frame)
    assert detections == []


def test_process_video_frame_with_detections():
    frame = np.zeros((640, 640, 3), dtype=np.uint8)

    with patch("src.detector.YOLO") as mock_yolo:
        model_mock = MagicMock()
        model_mock.names = {0: "tiger"}

        box_mock = MagicMock()
        box_mock.cls = 0
        box_mock.conf = 0.85

        xyxy_point = MagicMock()
        xyxy_point.cpu.return_value.numpy.return_value = np.array([10, 10, 100, 100])
        box_mock.xyxy = [xyxy_point]

        result_mock = MagicMock()
        result_mock.boxes = [box_mock]

        model_mock.return_value = [result_mock]
        mock_yolo.return_value = model_mock

        detector = AnimalDetector(model_path="yolov8n.pt", cooldown_seconds=0)
        annotated_frame, detections = detector.process_video_frame(frame)

    assert detections == [("tiger", 0.85)]
    assert annotated_frame.shape == frame.shape
    assert not np.array_equal(annotated_frame, frame)
    assert (annotated_frame != frame).any()


def test_extract_xyxy_from_nested_tensor_like():
    detector = AnimalDetector(model_path="yolov8n.pt", cooldown_seconds=0)

    class NestedMock:
        def __init__(self, arr):
            self._arr = np.array(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr.reshape(1, 4)

    nested = NestedMock([10, 10, 100, 100])
    coords = detector._extract_xyxy(nested)

    assert coords.tolist() == [10, 10, 100, 100]


def test_async_animal_detector():
    import time
    from src.detector import AsyncAnimalDetector

    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    with patch("src.detector.YOLO") as mock_yolo:
        model_mock = MagicMock()
        model_mock.names = {0: "tiger"}
        box_mock = MagicMock()
        box_mock.cls = 0
        box_mock.conf = 0.90
        xyxy_pt = MagicMock()
        xyxy_pt.cpu.return_value.numpy.return_value = np.array([20, 20, 120, 120])
        box_mock.xyxy = [xyxy_pt]
        res_mock = MagicMock()
        res_mock.boxes = [box_mock]
        model_mock.return_value = [res_mock]
        mock_yolo.return_value = model_mock

        detector = AnimalDetector(model_path="yolov8n.pt", cooldown_seconds=0)
        async_det = AsyncAnimalDetector(detector)

        try:
            async_det.update_frame(frame, min_confidence=0.5)
            # Give background worker brief moment to process
            time.sleep(0.1)
            annotated, alerts = async_det.render_and_get_alerts(frame)
            assert isinstance(annotated, np.ndarray)
            assert annotated.shape == frame.shape
            assert len(alerts) >= 1
            assert alerts[0][0] == "tiger"
        finally:
            async_det.stop()

