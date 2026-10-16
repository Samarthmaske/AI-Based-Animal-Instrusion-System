import os
import re
import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from config import ANIMAL_KEYWORDS


class AnimalDetector:
    """Wraps YOLO detection and produces annotated frames for animal intrusion detection."""

    DEFAULT_MODEL_PATH = "models/best.pt, yolov8n.pt" if os.path.exists("models/best.pt") else ("runs/detect/runs/tiger_detector/weights/best.pt, yolov8n.pt" if os.path.exists("runs/detect/runs/tiger_detector/weights/best.pt") else "yolov8n.pt")
    DEFAULT_COOLDOWN_SECONDS = 5.0

    def __init__(self, model_path: str = None, cooldown_seconds: float = None):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        # Support multiple models separated by comma for ensemble detection
        raw_paths = [p.strip() for p in self.model_path.split(",") if p.strip()]
        model_paths = []
        for p in raw_paths:
            if "best.pt" in p:
                if os.path.exists("models/best.pt"):
                    model_paths.append("models/best.pt")
                elif os.path.exists("runs/detect/runs/tiger_detector/weights/best.pt"):
                    model_paths.append("runs/detect/runs/tiger_detector/weights/best.pt")
                else:
                    print(f"Notice: Tiger model weights {p} not found. Skipping specialist model.")
            else:
                model_paths.append(p)
        if not model_paths:
            model_paths = ["yolov8n.pt"]

        self.models = [YOLO(p) for p in model_paths]
        
        # Configure YOLO-World models if open-vocabulary detection is used
        from config import DANGEROUS_ANIMALS, DOMESTIC_ANIMALS
        for model in self.models:
            if hasattr(model, "set_classes"):
                try:
                    model.set_classes(DANGEROUS_ANIMALS + DOMESTIC_ANIMALS)
                except Exception as e:
                    print(f"Note: YOLO-World classes not initialized: {e}")
        
        self.cooldown_seconds = (
            cooldown_seconds if cooldown_seconds is not None else self.DEFAULT_COOLDOWN_SECONDS
        )
        self.last_detection_time = defaultdict(lambda: 0.0)

        # Pre-warm models so inference starts immediately without initial PyTorch compilation lag
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        for model in self.models:
            try:
                model(dummy, imgsz=320, verbose=False)
            except Exception:
                pass

    def _normalize_label(self, label: str) -> str:
        normalized = re.sub(r"[^a-z0-9_]+", "_", label.lower().strip())
        normalized = re.sub(r"__+", "_", normalized).strip("_")
        return normalized

    def _label_tokens(self, label: str) -> list[str]:
        return [token for token in label.split("_") if token]

    def _is_animal_label(self, label: str, detect_only_dangerous: bool = False) -> bool:
        from config import DANGEROUS_ANIMALS, ANIMAL_KEYWORDS
        normalized = self._normalize_label(label)
        tokens = set(self._label_tokens(normalized))
        target_list = DANGEROUS_ANIMALS if detect_only_dangerous else ANIMAL_KEYWORDS

        # 1. Exact match
        if normalized in target_list:
            return True
        # 2. Token match (e.g. "tiger" in ["bengal", "tiger"])
        if any(t in target_list for t in tokens):
            return True
        # 3. Substring match (e.g. "boar" in "wild_boar" or "tiger" in "tiger_cub")
        if any(animal in normalized for animal in target_list):
            return True
        return False

    def _normalize_tensor(self, value):
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()

        arr = np.asarray(value)
        if arr.ndim == 0:
            return arr
        return arr.flatten()

    def _extract_xyxy(self, xyxy):
        xyxy_arr = self._normalize_tensor(xyxy)
        if xyxy_arr.ndim == 1 and xyxy_arr.size == 4:
            return xyxy_arr
        if xyxy_arr.ndim > 1:
            flattened = xyxy_arr.flatten()
            if flattened.size >= 4:
                return flattened[:4]
        raise ValueError("Unable to extract 4 coordinates from xyxy value")

    def _draw_detection(self, frame, box, label, confidence):
        x1, y1, x2, y2 = map(int, box)
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{label}: {confidence:.2f}"
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_w, text_h = text_size
        cv2.rectangle(frame, (x1, y1 - text_h - 8), (x1 + text_w + 8, y1), color, -1)
        cv2.putText(
            frame,
            text,
            (x1 + 4, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    def process_video_frame(self, frame, detect_only_dangerous: bool = False, min_confidence: float = 0.70):
        """Process an OpenCV frame and return annotated frame plus detected animal info.

        Parameters:
            frame: BGR image frame from OpenCV.

        Returns:
            annotated_frame: Frame with drawn bounding boxes, labels, and confidences.
            detected_animals: List of tuples [(animal_name, confidence), ...] for detections
                that passed the animal filter.
        """
        annotated_frame = frame.copy()
        detected_animals = {}
        now = time.time()

        for model in self.models:
            results = model(frame, imgsz=480, conf=float(min_confidence), verbose=False)
            if not results:
                continue

            for result in results:
                boxes = result.boxes
                if boxes is None or len(boxes) == 0:
                    continue

                for box in boxes:
                    cls_id = int(self._normalize_tensor(box.cls).item())
                    label = model.names.get(cls_id, str(cls_id)).lower()
                    confidence = float(self._normalize_tensor(box.conf).item())

                    if not self._is_animal_label(label, detect_only_dangerous):
                        continue
                    
                    # Ignore low-confidence detections based on user setting
                    if confidence < min_confidence:
                        continue

                    # Keep the highest confidence for each animal label in the frame.
                    if label not in detected_animals or confidence > detected_animals[label]:
                        detected_animals[label] = confidence

                    box_data = self._extract_xyxy(box.xyxy[0]).astype(int).tolist()
                    self._draw_detection(annotated_frame, box_data, label, confidence)

        # If tiger model detected 'tiger', suppress any false 'zebra' misclassification from base COCO model
        if "tiger" in detected_animals and "zebra" in detected_animals:
            del detected_animals["zebra"]

        filtered_animals = []
        for animal_label, confidence in detected_animals.items():
            last_time = self.last_detection_time[animal_label]
            if now - last_time >= self.cooldown_seconds:
                filtered_animals.append((animal_label, confidence))
                self.last_detection_time[animal_label] = now

        return annotated_frame, filtered_animals
