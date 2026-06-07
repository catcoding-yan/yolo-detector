from detector.yolo_detector import YOLODetector
from detector.visualizer import Visualizer
import cv2

# 临时配置：检测所有类别，阈值降低到 0.3 方便看到结果
config = {
    "model": {"name": "yolov8n.pt", "conf_threshold": 0.3},
    "target_classes": [],   # 空列表 = 检测全部80类
}

detector = YOLODetector(config)
visualizer = Visualizer()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

print("摄像头已打开，按 q 退出...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    detections = detector.detect(frame)
    annotated = visualizer.draw(frame, detections)

    # 显示检测数量
    cv2.putText(annotated, f"Detected: {len(detections)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Camera Test", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()