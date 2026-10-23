import os
import sys
from pathlib import Path
import torch
from ultralytics import YOLO


def train_80_animal_model(
    data_yaml_path: str = "Animal Dataset/data.yaml",
    epochs: int = 30,
    batch_size: int = 16,
    imgsz: int = 640,
    base_model: str = "yolov8n.pt",
):
    """
    Train a custom YOLOv8 model for 80 animal classes with hardware detection.
    """
    yaml_path = Path(data_yaml_path)
    if not yaml_path.exists():
        # Check alternative casing
        alt = Path("animal dataset/data.yaml")
        if alt.exists():
            yaml_path = alt
        else:
            print(f"Error: Cannot find dataset YAML at '{data_yaml_path}'.")
            return

    print("=" * 60)
    print("AI Animal Intrusion System - 80 Animal Model Training")
    print("=" * 60)
    print(f"Dataset YAML : {yaml_path.resolve()}")
    print(f"Base Model   : {base_model}")
    print(f"Epochs       : {epochs}")
    print(f"Batch Size   : {batch_size}")
    print(f"Image Size   : {imgsz}")

    # Hardware & Accelerator Check
    has_cuda = torch.cuda.is_available()
    device = 0 if has_cuda else "cpu"
    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        print(f"Accelerator  : GPU (CUDA 0: {gpu_name}, {vram_mb:.0f} MB VRAM)")
        if vram_mb < 5000 and batch_size > 16:
            print("Note: 4GB GPU detected. Recommended batch size: 8 or 16.")
    else:
        print("Accelerator  : CPU only (No CUDA detected in current PyTorch build)")
        print("TIP: You have an NVIDIA GPU! To train 10x-20x faster, run:")
        print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

    print("\nLoading base model weights...")
    model = YOLO(base_model)

    print("\nStarting training...")
    try:
        results = model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            project="runs/train",
            name="animal_80_detector",
            exist_ok=True,
            plots=True,
        )

        best_weights = Path("runs/train/animal_80_detector/weights/best.pt")
        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        if best_weights.exists():
            print(f"Best weights saved to: {best_weights.resolve()}")
            print("\nTo deploy this model in the surveillance dashboard:")
            print(f"1. In app.py, load: {best_weights}")
            print("2. Or select it from the 'Active Model Deployer' in Tab 3 of the Web App.")
        else:
            print("Finished training. Check 'runs/train/animal_80_detector/' for outputs.")

    except Exception as e:
        print(f"\nTraining encountered an error: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv8 on 80 Animal Classes")
    parser.add_argument("--data", default="Animal Dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs (default: 30)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model weights (default: yolov8n.pt)")

    args = parser.parse_args()
    train_80_animal_model(
        data_yaml_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        base_model=args.model,
    )
