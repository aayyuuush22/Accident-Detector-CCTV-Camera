from ultralytics import YOLO
import cv2
import os

# Check for trained model first, fallback to pre-trained if not available
model_path = "runs/detect/accident_detector/weights/best.pt"
if not os.path.exists(model_path):
    print(f"Trained model not found at {model_path}. Using pre-trained YOLOv8n model.")
    model = YOLO("yolov8n.pt")
else:
    print(f"Using trained accident detector model: {model_path}")
    model = YOLO(model_path)

cap = cv2.VideoCapture(0)  # webcam
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model.predict(frame)
    frame = results[0].plot()  # draw boxes
    cv2.imshow("Accident Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
