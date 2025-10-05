from ultralytics import YOLO
import cv2
import time
from notification_system import send_alert_notification, get_current_location

# --- Configuration ---
# NOTE: Update this path to where your trained model 'best.pt' is saved
MODEL_PATH = "emergency_detector_yolov8/best_detector_model/weights/best.pt"
CAMERA_SOURCE = 0 # Use 0 for webcam, or a path/URL like "rtsp://..." for a network stream

# Threshold for sending an alert (e.g., 0.7 for 70% confidence)
ALERT_CONFIDENCE_THRESHOLD = 0.65

# Cooldown time in seconds between sending alerts for the SAME event type
ALERT_COOLDOWN_SECONDS = 60

# Event tracking for cooldown mechanism
last_alert_time = {
    'fire': 0,
    'smoke': 0,
    'car_accident': 0
}

def main():
    """Initializes the model, camera stream, and runs the detection loop."""
    print(f"Loading YOLO model from: {MODEL_PATH}")
    try:
        # Load your trained custom model (must contain 'fire', 'smoke', 'car_accident')
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you have trained the model and updated the MODEL_PATH variable.")
        return

    print(f"Opening video capture from source: {CAMERA_SOURCE}")
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {CAMERA_SOURCE}.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream or camera disconnected.")
            break

        # Run detection (use the same arguments as during training for consistency)
        # Use verbose=False to keep the console clean during continuous detection
        results = model.predict(
            source=frame, 
            imgsz=640, 
            conf=0.45, 
            verbose=False,
            # Adjust these for better real-time performance if needed:
            # max_det=5, 
            # half=True # Use half precision (FP16) on GPU for speed
        )

        # Process results and check for alerts
        current_frame_detections = {}
        
        # YOLO's plot() function draws boxes and labels automatically, 
        # but we iterate over the boxes to extract detection data for the alert system.
        if results and results[0].boxes:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Get the class name using the map from the results object
                event_type = model.names[cls_id]

                # Check if the detected event meets the confidence threshold
                if conf >= ALERT_CONFIDENCE_THRESHOLD:
                    current_frame_detections[event_type] = max(
                        current_frame_detections.get(event_type, 0.0), conf
                    )

        # Check and trigger alerts based on the collected detections
        for event_type, max_conf in current_frame_detections.items():
            if event_type in last_alert_time:
                time_since_last_alert = time.time() - last_alert_time[event_type]
                
                if time_since_last_alert > ALERT_COOLDOWN_SECONDS:
                    # Time to send a new alert
                    location = get_current_location() # Get GPS coordinates
                    send_alert_notification(event_type, location, max_conf)
                    
                    # Reset the cooldown timer for this event type
                    last_alert_time[event_type] = time.time()
                else:
                    print(f"Cooldown active for {event_type}. Next alert in {ALERT_COOLDOWN_SECONDS - time_since_last_alert:.1f} seconds.")


        # Display the frame with bounding boxes (using the built-in plot function)
        annotated_frame = results[0].plot()
        cv2.imshow("Emergency Detector Live Stream", annotated_frame)
        
        # Exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stream stopped.")

if __name__ == "__main__":
    main()