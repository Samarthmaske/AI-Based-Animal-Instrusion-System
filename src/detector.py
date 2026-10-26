import os
import re
import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import torch
    if not torch.cuda.is_available():
        num_cores = os.cpu_count() or 4
        torch.set_num_threads(max(1, min(4, num_cores // 2)))
except Exception:
    pass

from config import ANIMAL_KEYWORDS


class AnimalDetector:
    """Wraps YOLO detection and produces annotated frames for animal intrusion detection."""

    DEFAULT_MODEL_PATH = (
        "models/best.pt, models/animals80_best.pt, yolov8n.pt"
        if os.path.exists("models/best.pt") and os.path.exists("models/animals80_best.pt")
        else (
            "models/best.pt, yolov8n.pt"
            if os.path.exists("models/best.pt")
            else "yolov8n.pt"
        )
    )
    DEFAULT_COOLDOWN_SECONDS = 5.0

    def __init__(self, model_path: str = None, cooldown_seconds: float = None):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        # Support multiple models separated by comma for ensemble detection
        raw_paths = [p.strip() for p in self.model_path.split(",") if p.strip()]
        model_paths = []
        for p in raw_paths:
            if os.path.exists(p):
                model_paths.append(p)
            elif "best.pt" in p:
                if os.path.exists("models/best.pt"):
                    model_paths.append("models/best.pt")
                elif os.path.exists("runs/detect/runs/tiger_detector/weights/best.pt"):
                    model_paths.append("runs/detect/runs/tiger_detector/weights/best.pt")
                else:
                    print(f"Notice: Specialist model weights '{p}' not found. Skipping.")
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
        self.last_boxes = []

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
        # Dangerous animals shown in high-alert red/orange, domestic/safe in emerald green
        from config import DANGEROUS_ANIMALS
        is_dangerous = any(d in label.lower() for d in DANGEROUS_ANIMALS)
        color = (25, 35, 235) if is_dangerous else (45, 210, 55)

        # 1. Bounding box rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 2. Tag with animal name and confidence percentage
        tag = f"{label.upper()} {int(confidence * 100)}%"
        text_size, _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        text_w, text_h = text_size

        # Clamp tag position so it never overflows off-screen
        tag_y1 = max(0, y1 - text_h - 8)
        tag_y2 = y1 if y1 - text_h - 8 >= 0 else min(frame.shape[0], y1 + text_h + 8)
        tag_x2 = min(frame.shape[1], x1 + text_w + 10)

        # Filled pill background
        cv2.rectangle(frame, (x1, tag_y1), (tag_x2, tag_y2), color, -1)

        # Crisp white text with antialiasing
        text_baseline = tag_y2 - 5 if y1 - text_h - 8 < 0 else y1 - 4
        cv2.putText(
            frame,
            tag,
            (x1 + 5, text_baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _box_iou(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
        union = a1 + a2 - inter
        return (inter / union) if union > 0 else 0.0

    def _apply_nms(self, boxes_list, iou_thresh: float = 0.45):
        """Perform Non-Maximum Suppression with semantic cross-species disambiguation.
        
        - Resolves Zebra vs Tiger pattern misclassification (Tiger priority on striped predator features).
        - Prevents single-class specialist false positives from overriding genuine multi-class detections.
        """
        if not boxes_list:
            return []

        # 1. Cross-Species Semantic Disambiguation
        tiger_boxes = [b for b in boxes_list if b[1] == 'tiger']
        resolved = []
        for box_data, label, conf in boxes_list:
            # A. If COCO misclassified striped tiger as zebra, give tiger precedence
            if label == 'zebra':
                if any(self._box_iou(box_data, tb[0]) > 0.30 for tb in tiger_boxes):
                    continue  # Suppress false zebra

            # B. Single-class specialist false positives on domestic animals/livestock
            # If domestic animal is detected by multi-class model with solid confidence,
            # suppress weak/medium single-class tiger false positives on that box
            if label == 'tiger' and conf < 0.85:
                is_false_tiger = False
                for ob_data, olbl, oconf in boxes_list:
                    if olbl in ['horse', 'cow', 'cattle', 'bull', 'dog', 'cat', 'sheep', 'bird', 'giraffe', 'elephant', 'bear'] and oconf >= 0.45:
                        if self._box_iou(box_data, ob_data) > 0.35:
                            is_false_tiger = True
                            break
                if is_false_tiger:
                    continue

            resolved.append((box_data, label, conf))

        # 2. Sort by confidence and apply Non-Maximum Suppression
        resolved.sort(key=lambda x: x[2], reverse=True)
        kept = []
        for candidate in resolved:
            c_box, c_label, c_conf = candidate
            overlap = False
            for k_box, k_label, k_conf in kept:
                if self._box_iou(c_box, k_box) > iou_thresh:
                    overlap = True
                    break
            if not overlap:
                kept.append(candidate)
        return kept

    def process_video_frame(
        self,
        frame,
        detect_only_dangerous: bool = False,
        min_confidence: float = 0.35,
        ignore_marine: bool = False,
        draw: bool = True,
    ):
        """Process an OpenCV frame and return annotated frame plus detected animal info.

        Parameters:
            frame: BGR image frame from OpenCV.
            detect_only_dangerous: If True, only trigger on apex predators and dangerous animals.
            min_confidence: Minimum detection confidence threshold (default 0.35).
            ignore_marine: If True, ignore aquatic/marine animals (Whale, Shark, Jellyfish, etc.).
            draw: If True, draw bounding boxes onto frame; if False, skip drawing for background inference.

        Returns:
            annotated_frame: Frame with drawn bounding boxes, labels, and confidences (or raw frame if draw=False).
            detected_animals: List of tuples [(animal_name, confidence), ...] for detections
                that passed the animal filter.
        """
        annotated_frame = frame.copy() if draw else frame
        raw_boxes = []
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

                    # Filter marine animals for land/farm security when requested
                    if ignore_marine:
                        from config import AQUATIC_MARINE_ANIMALS
                        norm_lbl = self._normalize_label(label)
                        if any(m in norm_lbl for m in AQUATIC_MARINE_ANIMALS):
                            continue

                    box_data = self._extract_xyxy(box.xyxy[0]).astype(int).tolist()
                    raw_boxes.append((box_data, label, confidence))

        # Perform cross-model NMS and semantic disambiguation
        nms_boxes = self._apply_nms(raw_boxes, iou_thresh=0.45)
        self.last_boxes = nms_boxes

        detected_animals = {}
        for box_data, label, confidence in nms_boxes:
            if draw:
                self._draw_detection(annotated_frame, box_data, label, confidence)
            if label not in detected_animals or confidence > detected_animals[label]:
                detected_animals[label] = confidence

        # Safety check: if tiger is detected, remove any duplicate zebra entries
        if "tiger" in detected_animals and "zebra" in detected_animals:
            del detected_animals["zebra"]

        filtered_animals = []
        for animal_label, confidence in detected_animals.items():
            last_time = self.last_detection_time[animal_label]
            if now - last_time >= self.cooldown_seconds:
                filtered_animals.append((animal_label, confidence))
                self.last_detection_time[animal_label] = now

        return annotated_frame, filtered_animals

    def draw_cached_detections(self, frame):
        """Quickly draws the last detected bounding boxes onto a new video frame in <1ms without re-running YOLO."""
        annotated = frame.copy()
        for box_data, label, conf in getattr(self, "last_boxes", []):
            self._draw_detection(annotated, box_data, label, conf)
        return annotated


class AsyncAnimalDetector:
    """Asynchronous threaded detector that decouples YOLO inference from the video rendering loop.

    Ensures the surveillance video streams at full 60 FPS without frame-by-frame stutter,
    while running YOLO inference in the background and continuously tracking bounding boxes.
    """

    def __init__(self, detector: AnimalDetector):
        import threading
        self.detector = detector
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        self.pending_frame = None
        self.active_boxes = []
        self.missed_detections = 0
        self.pending_alerts = []
        self.is_running = True
        self.thread = threading.Thread(target=self._inference_worker, daemon=True)
        self.thread.start()

    def update_frame(
        self,
        frame,
        detect_only_dangerous: bool = False,
        min_confidence: float = 0.55,
        ignore_marine: bool = False,
        *args,
        **kwargs,
    ):
        """Pass the latest video frame to the background detector without blocking playback.

        Only copies when the background worker is idle and ready for a new frame,
        eliminating redundant per-frame allocations during high-framerate video playback.
        """
        with self.lock:
            if self.pending_frame is None:
                self.pending_frame = (frame.copy(), detect_only_dangerous, min_confidence, ignore_marine)
                self.new_frame_event.set()

    @staticmethod
    def _box_iou(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
        union = a1 + a2 - inter
        return (inter / union) if union > 0 else 0.0

    def _smooth_boxes(self, new_boxes):
        if not self.active_boxes or not new_boxes:
            return new_boxes

        smoothed = []
        for n_box, n_label, n_conf in new_boxes:
            best_match = None
            best_iou = 0.30
            for p_box, p_label, _ in self.active_boxes:
                if p_label == n_label:
                    iou = self._box_iou(n_box, p_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_match = p_box

            if best_match is not None:
                # 70% new detection, 30% previous frame for jitter-free fluid tracking
                s_box = [
                    int(round(0.7 * n + 0.3 * p))
                    for n, p in zip(n_box, best_match)
                ]
                smoothed.append((s_box, n_label, n_conf))
            else:
                smoothed.append((n_box, n_label, n_conf))
        return smoothed

    def _inference_worker(self):
        while self.is_running:
            self.new_frame_event.wait(timeout=0.04)
            self.new_frame_event.clear()
            item = None
            with self.lock:
                if self.pending_frame is not None:
                    item = self.pending_frame
                    self.pending_frame = None
            if item is None:
                continue

            frame, detect_only_dangerous, min_confidence, ignore_marine = item
            try:
                import torch
                with torch.inference_mode():
                    _, detections = self.detector.process_video_frame(
                        frame,
                        detect_only_dangerous=detect_only_dangerous,
                        min_confidence=min_confidence,
                        ignore_marine=ignore_marine,
                        draw=False,
                    )
                raw_boxes = list(getattr(self.detector, "last_boxes", []))
                if raw_boxes:
                    self.missed_detections = 0
                    smoothed_boxes = self._smooth_boxes(raw_boxes)
                elif self.missed_detections < 4 and self.active_boxes:
                    self.missed_detections += 1
                    smoothed_boxes = self.active_boxes
                else:
                    smoothed_boxes = []

                with self.lock:
                    self.active_boxes = smoothed_boxes
                    if detections:
                        self.pending_alerts.extend(detections)
            except Exception:
                pass
            time.sleep(0.005)

    def render_and_get_alerts(self, frame):
        """Draw active detection bounding boxes onto current frame (<1ms) and return new alert triggers."""
        with self.lock:
            boxes = list(self.active_boxes)
            alerts = list(self.pending_alerts)
            self.pending_alerts.clear()

        for box_data, label, conf in boxes:
            self.detector._draw_detection(frame, box_data, label, conf)

        return frame, alerts

    def clear(self):
        with self.lock:
            self.active_boxes.clear()
            self.pending_alerts.clear()
            self.pending_frame = None

    def stop(self):
        self.is_running = False
