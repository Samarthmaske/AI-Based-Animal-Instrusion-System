import sys
sys.path.append(".")
import cv2
from src.detector import AnimalDetector
import time

detector = AnimalDetector(model_path="yolov8n.pt, runs/detect/runs/tiger_detector/weights/best.pt")
print("Loaded models:", len(detector.models))
for i, m in enumerate(detector.models):
    print(f"Model {i} classes:", len(m.names))
