"""
Train YOLOv8 on the 80-Class Animal Dataset.

This script handles:
- Dataset verification (Animal Dataset/data.yaml)
- Hardware & CUDA acceleration check (detects NVIDIA GPU e.g., RTX 2050)
- VRAM optimization (batch=8 default for 4GB VRAM to prevent Out Of Memory errors)
- Automated weight export to models/animals80_best.pt
"""

import argparse
import os
import shutil
import sys
from pathlib import Path


def check_environment():
    """Verify PyTorch and GPU acceleration status."""
    import torch

    print("=" * 60)
    print("Environment & Acceleration Diagnostics:")
    print(f"  PyTorch Version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available:  {cuda_available}")

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU Detected:    {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return "cuda:0", vram_gb
    else:
        print("\n[WARNING] PyTorch is running in CPU-ONLY mode!")
        print("Training 80 animal classes (~7,100 images) on CPU will take many hours.")
        print("To enable GPU acceleration on your NVIDIA GeForce GPU, run:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        print("=" * 60)
        return "cpu", 0.0


def train(
    data_yaml: str = "Animal Dataset/data.yaml",
    epochs: int = 30,
    batch: int = None,
    imgsz: int = 640,
    base_model: str = "yolov8n.pt",
    device: str = None,
    workers: int = None,
    project: str = "runs/train",
    name: str = "animal_80_detector",
    resume: bool = False,
):
    """Run YOLOv8 training on the 80-class dataset."""
    import gc

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: ultralytics is not installed. Please run: pip install ultralytics")
        sys.exit(1)

    if not os.path.exists(data_yaml):
        print(f"Error: Dataset YAML not found at '{data_yaml}'.")
        print("Please ensure the 'Animal Dataset' folder exists in the project root.")
        sys.exit(1)

    detected_device, vram_gb = check_environment()
    target_device = device if device is not None else (0 if detected_device != "cpu" else "cpu")
    num_workers = workers if workers is not None else (0 if sys.platform == "win32" else 2)

    # Guardrails for batch size based on VRAM
    if batch is None:
        if detected_device != "cpu" and vram_gb <= 4.5:
            # 4GB VRAM GPU (like RTX 2050): batch 8 is safe with imgsz 640
            batch = 8
            print(f"-> Automatically selected batch size = {batch} to fit {vram_gb:.1f} GB VRAM.")
        elif detected_device != "cpu":
            batch = 16
        else:
            batch = 4

    # Determine if resuming from checkpoint
    checkpoint_candidates = [
        Path("runs/detect/runs/train") / name / "weights" / "last.pt",
        Path(project) / name / "weights" / "last.pt",
    ]
    existing_ckpt = next((p for p in checkpoint_candidates if p.exists()), None)

    if resume and existing_ckpt:
        print(f"\nResuming training from checkpoint: {existing_ckpt}")
        model = YOLO(str(existing_ckpt))
        model.add_callback("on_train_epoch_end", lambda t: gc.collect())
        results = model.train(resume=True)
    else:
        print(f"\nConfiguration:")
        print(f"  Dataset YAML: {data_yaml}")
        print(f"  Base Model:   {base_model}")
        print(f"  Epochs:       {epochs}")
        print(f"  Batch Size:   {batch}")
        print(f"  Image Size:   {imgsz}")
        print(f"  Workers:      {num_workers}")
        print(f"  Device:       {target_device}")
        print(f"  Output Dir:   {project}/{name}\n")

        print(f"Loading base model: {base_model}...")
        model = YOLO(base_model)
        model.add_callback("on_train_epoch_end", lambda t: gc.collect())

        print("Starting training on 80 animal classes...")
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=target_device,
            project=project,
            name=name,
            exist_ok=True,
            workers=num_workers,
            amp=True,  # Automatic Mixed Precision for speed and VRAM saving
        )

    # Locate best.pt from run output
    possible_best = [
        Path("runs/detect/runs/train") / name / "weights" / "best.pt",
        Path(project) / name / "weights" / "best.pt",
    ]
    best_weights = next((p for p in possible_best if p.exists()), None)

    if best_weights and best_weights.exists():
        os.makedirs("models", exist_ok=True)
        deployed_dest = Path("models/animals80_best.pt")
        shutil.copy(best_weights, deployed_dest)
        print("\n" + "=" * 60)
        print("Training Complete!")
        print(f"Best model weights saved to: {best_weights}")
        print(f"Copied to active deployment path: {deployed_dest}")
        print("=" * 60)
        print("\nTo activate this 80-class model in the system:")
        print("1. In Streamlit UI: Select 'models/animals80_best.pt' under 'Model Training & Management' -> 'Active Model Deployer'")
        print("2. Or pass it when initializing: AnimalDetector('models/animals80_best.pt')")
    else:
        print(f"\nTraining completed, but weights file not found. Check runs/detect/runs/train/{name}.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on 80 Animal Classes")
    parser.add_argument("--data", type=str, default="Animal Dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=None, help="Batch size (default: auto 8 for 4GB GPU)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution (320, 480, or 640)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained base model (yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--device", type=str, default=None, help="Device to train on (e.g., '0' or 'cpu')")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader workers (0 prevents Windows pagefile error 1455)")
    parser.add_argument("--name", type=str, default="animal_80_detector", help="Run name")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        base_model=args.model,
        device=args.device,
        workers=args.workers,
        name=args.name,
        resume=args.resume,
    )
