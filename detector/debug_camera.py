import sys
import cv2
import numpy as np
from ultralytics import YOLO

# ========== 第1步：检查基础库 ==========
print("1. 导入成功：cv2, numpy, ultralytics")

# ========== 第2步：强制加载模型 ==========
print("2. 开始加载模型...")
try:
    model = YOLO("yolov8n.pt")
    print("   模型加载成功！")
except Exception as e:
    print(f"   模型加载失败：{e}")
    sys.exit(1)

# ========== 第3步：打开摄像头 ==========
print("3. 打开摄像头...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("   摄像头无法打开，尝试索引 1...")
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("   摄像头打开失败，请检查设备")
        sys.exit(1)
print("   摄像头已连接")

# ========== 第4步：读取一帧并测试推理 ==========
print("4. 读取一帧用于测试...")
ret, frame = cap.read()
if not ret or frame is None:
    print("   无法读取帧")
    cap.release()
    sys.exit(1)
print(f"   帧尺寸: {frame.shape}")

# 首次推理（可能慢）
print("5. 正在对第一帧进行推理...")
results = model(frame, conf=0.25, verbose=False)  # 极低阈值，verbose=False减少干扰
boxes = results[0].boxes
if boxes is not None and len(boxes) > 0:
    print(f"   第一帧检测到 {len(boxes)} 个目标！")
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names.get(cls_id, str(cls_id))
        print(f"      - {name}: {conf:.2f}")
else:
    print("   第一帧未检测到任何目标（可能是画面中无物体，但模型正常工作）")

# ========== 第5步：进入循环，每帧显示信息 ==========
print("\n6. 进入实时循环，按 q 退出...")
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.25, verbose=False)
    boxes = results[0].boxes
    detections = []

    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append((name, conf, x1, y1, x2, y2))

            # 绘制框
            color = (0, 255, 0)  # 绿色
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 显示状态信息
    info = f"Frame: {frame_count} | Detections: {len(detections)}"
    cv2.putText(frame, info, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Debug Camera", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

    # 每30帧打印一次检测结果
    if frame_count % 30 == 0 and detections:
        print(f"Frame {frame_count}: {len(detections)} objects")
        for name, conf, _, _, _, _ in detections:
            print(f"  - {name}: {conf:.2f}")

    frame_count += 1

cap.release()
cv2.destroyAllWindows()
print("程序正常退出")