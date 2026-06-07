from ultralytics import YOLO
from detector.base_detector import BaseDetector

class YOLODetector(BaseDetector):
    def load_model(self):
        model_name = self.config['model']['name']
        self.model = YOLO(model_name)
        self.conf_threshold = self.config['model']['conf_threshold']

        # 从模型获取类别名 (例如 {0: 'person', ...})
        self.classes = self.model.names

        # 解析要检测的目标类别
        target_names = self.config.get('target_classes', [])
        if not target_names:
            self.target_ids = list(self.classes.keys())
        else:
            self.target_ids = []
            for t in target_names:
                if isinstance(t, int):
                    if t in self.classes:
                        self.target_ids.append(t)
                elif isinstance(t, str):
                    for cid, cname in self.classes.items():
                        if cname.lower() == t.lower():
                            self.target_ids.append(cid)
                            break

    def detect(self, image):
        results = self.model(image, conf=self.conf_threshold)
        detections = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id not in self.target_ids:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                detections.append({
                    'class_id': cls_id,
                    'class_name': self.classes[cls_id],
                    'bbox': (x1, y1, x2, y2),
                    'center': (cx, cy),
                    'width': w,
                    'height': h,
                    'area': w * h,
                    'confidence': conf
                })
        return detections