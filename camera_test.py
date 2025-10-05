from ultralytics import YOLO
import cv2

model = YOLO("runs/train/fs_model/weights/best.pt")

cap = cv2.VideoCapture(0)  # webcam
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model.predict(frame)
    frame = results[0].plot()  # draw boxes
    cv2.imshow("Fire & Smoke Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
