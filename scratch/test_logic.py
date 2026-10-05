import torch
from ultralytics import YOLO

class MockBox:
    def __init__(self, cls, conf):
        self.cls = torch.tensor([cls])
        self.conf = torch.tensor([conf])

def test_logic():
    boxes = [MockBox(1, 0.7015)]
    min_confidence = 0.85
    for box in boxes:
        confidence = float(box.conf.item())
        if confidence < min_confidence:
            print(f"Skipped! {confidence} < {min_confidence}")
        else:
            print("Kept!")

test_logic()
