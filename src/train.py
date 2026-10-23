from pathlib import Path
import time
from typing import Optional


def train_yolov8(
    data_yaml: str,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    base_model: str = "yolov8n.pt",
    project: str = "runs/train",
    name: Optional[str] = None,
):
    """Train a YOLOv8 model using Ultralytics.

    Parameters:
        data_yaml: Path to the dataset `data.yaml`.
        epochs: Number of training epochs.
        imgsz: Image size (square) to use for training.
        batch: Batch size.
        base_model: Pretrained base model to start from (e.g. `yolov8n.pt`).
        project: Directory where runs are saved.
        name: Optional run name. If not provided a timestamped name is used.

    Returns:
        str: Path to the best weights file if found, otherwise the run directory.
    """
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("Unable to import ultralytics. Is it installed?") from exc

    run_name = name or f"custom_{int(time.time())}"
    model = YOLO(base_model)

    import sys
    workers = 0 if sys.platform == "win32" else 2
    # Call the train API. This is a blocking call and will run until training finishes.
    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, project=project, name=run_name, exist_ok=True, workers=workers)

    run_dir = Path(project) / run_name

    # Common places ultralytics saves the best weights; try multiple locations.
    candidates = [run_dir / "best.pt", run_dir / "weights" / "best.pt", run_dir / "checkpoints" / "best.pt"]
    for cand in candidates:
        if cand.exists():
            return str(cand)

    # If nothing found, return the run directory so the caller can inspect outputs.
    return str(run_dir)
