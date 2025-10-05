from ultralytics import YOLO

# Load the tiny YOLOv8 model for initial training weight
# We recommend using a powerful GPU if possible for training.
model = YOLO("yolov8n.pt")

# Train the model with the updated dataset (data.yaml)
# NOTE: Update the 'data' path if you save data.yaml elsewhere.
# Ensure the paths inside data.yaml (train/val) are correctly set before running this.
model.train(
    data="data.yaml",   # Path to your YAML file (MUST contain all 3 classes)
    epochs=100,         # Increased epochs for better learning (adjust based on dataset size)
    imgsz=640,          # Image size
    batch=8,            # Use a smaller batch size if you have less GPU VRAM
    project="emergency_detector_yolov8",
    name="best_detector_model"
)

# After successful training, your trained model will be saved at:
# emergency_detector_yolov8/best_detector_model/weights/best.pt
