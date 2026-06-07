import cv2
import numpy as np

class Visualizer:
    def __init__(self, class_colors=None):
        self.class_colors = class_colors or {}
        self.rng = np.random.RandomState(42)

    def get_color(self, class_id):
        if class_id not in self.class_colors:
            self.class_colors[class_id] = tuple(self.rng.randint(0, 256, 3).tolist())
        return self.class_colors[class_id]

    def draw(self, image, detections, show_details=True):
        annotated = image.copy()
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            color = self.get_color(det['class_id'])

            # 画矩形框
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # 画中心点
            cx, cy = det['center']
            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

            if show_details:
                label = f"{det['class_name']}: {det['confidence']:.2f}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                # 防止标签超出图像顶部
                label_y = max(y1 - lh - 5, 0)
                cv2.rectangle(annotated, (x1, label_y), (x1 + lw, y1), color, -1)
                cv2.putText(annotated, label, (x1, y1 - 5 if y1 - 5 > 0 else y1 + lh + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                # 编号
                cv2.putText(annotated, f"#{i+1}", (cx + 5, cy - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        return annotated