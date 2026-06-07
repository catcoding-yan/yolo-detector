import cv2
from datetime import datetime

def run_video_pipeline(detector, visualizer, config):
    if config['input']['type'] == 'webcam':
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(config['input']['source'])

    if not cap.isOpened():
        print("无法打开视频源")
        return

    show_details = True  # 关键：必须定义
    print("按 q 退出，s 截图，p 打印检测，c 切换详情显示")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        annotated = visualizer.draw(frame, detections, show_details)

        # 显示信息
        info = f"Detected: {len(detections)} | q:quit s:save p:print c:details"
        cv2.putText(annotated, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("My Detector", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"已保存: {filename}")
        elif key == ord('p'):
            for i, det in enumerate(detections, 1):
                print(f"#{i} {det['class_name']} {det['confidence']:.2f} {det['bbox']}")
        elif key == ord('c'):
            show_details = not show_details
            print(f"详细信息显示: {'开启' if show_details else '关闭'}")

    cap.release()
    cv2.destroyAllWindows()