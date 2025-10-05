# detect_stream.py
from ultralytics import YOLO
import cv2
import time

# load a pretrained YOLOv8n (nano) model for speed
model = YOLO("yolov8n.pt")  # downloads automatically first time
# classes of interest (COCO): car=2, truck=7, bus=5, person=0, motorcycle=3
CLASSES = ["person","bicycle","car","motorcycle","bus","truck"]

cap = cv2.VideoCapture(0)  # 0 = webcam; or "video.mp4"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # run detection (returns a list of Results)
    results = model.predict(source=frame, imgsz=640, conf=0.45, verbose=False)

    # draw boxes (simplified)
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            label = r.names[cls]
            if label in CLASSES:
                cv2.rectangle(frame, (x1,y1),(x2,y2), (0,255,0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1,y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("Detections", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


