from ultralytics import YOLO
import os

def train_model():
    """
    Train a YOLOv8 model on the accident detection dataset
    """
    # Load a pre-trained YOLOv8n model (small, faster training)
    model = YOLO('yolov8n.pt')
    
    # Train the model using your custom dataset and settings
    results = model.train(
        data='data.yaml',         # Path to data.yaml
        epochs=50,                # Number of training epochs (adjust as needed)
        imgsz=640,                # Image size
        batch=8,                  # Batch size (reduced to avoid memory issues)
        patience=10,              # Early stopping patience
        name='accident_detector', # Project name for saving results
        verbose=True,             # Print detailed information during training
        augment=True              # Use data augmentation to improve model robustness
    )
    
    print(f"Training complete! Model saved at: {results.save_dir}")
    return results

if __name__ == "__main__":
    # Ensure we're in the correct directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"Working directory: {os.getcwd()}")
    
    # Start training
    print("Starting model training...")
    train_model()