import os
from ultralytics import YOLO

def train_tiger_model():
    """
    Script to train a custom YOLOv8 model for detecting ONLY tigers.
    
    PRE-REQUISITE: 
    You need a dataset containing images of tigers and their bounding boxes in YOLO format.
    1. Go to Roboflow Universe (https://universe.roboflow.com/)
    2. Search for a "Tiger" object detection dataset.
    3. Export the dataset in "YOLOv8" format.
    4. Download and extract it into a folder named 'tiger_dataset' in your project root.
    5. Update the `data_yaml_path` below if your yaml file has a different name.
    """
    
    # Path to your dataset's YAML file. 
    # Usually this is inside the extracted dataset folder (e.g., 'tiger_dataset/data.yaml')
    data_yaml_path = "tiger_dataset/data.yaml"
    
    if not os.path.exists(data_yaml_path):
        print(f"Error: Could not find the dataset YAML at '{data_yaml_path}'.")
        print("Please download a Tiger dataset from Roboflow in YOLOv8 format and extract it to 'tiger_dataset/'.")
        return

    print("Loading base YOLOv8 model (yolov8n.pt)...")
    # Load a pretrained YOLO model (we start with 'n' for nano as it trains faster and is lightweight)
    model = YOLO('yolov8n.pt')

    print("Starting training on Tiger dataset...")
    # Train the model
    # Adjust 'epochs' depending on how accurate you need the model (e.g., 50 to 100 for better accuracy)
    results = model.train(
        data=data_yaml_path,
        epochs=5,        # Reduced from 50 to 5 for faster training (increase later for better accuracy)
        imgsz=320,       # Reduced from 640 to 320 to speed up CPU training
        batch=16,        # Batch size
        project="runs",  # Where to save the models
        name="tiger_detector", # Name of the folder for this training run
        exist_ok=True
    )

    print("\n--- Training Complete! ---")
    print("Your new custom model weights have been saved.")
    print("You can find the best model weights at: runs/detect/runs/tiger_detector/weights/best.pt")
    print("\nTo use this model in the app:")
    print("1. Enter 'runs/detect/runs/tiger_detector/weights/best.pt' in the 'YOLO Model Path' field in the sidebar of the Streamlit app.")

if __name__ == "__main__":
    train_tiger_model()