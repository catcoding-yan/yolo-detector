import os
import cv2
import json
from datetime import datetime

def run_image_pipeline(detector,visualizer,config):
    img_path = config['input']['source']
    if not os.path.exists(img_path):
        print(f"文件不存在：{img_path}")
        return

    img = cv2.imread(img_path)
    if img is None:
        print("无法读取图像")
        return

    detections = detector.detect(img)
    #打印
    print(f"检测到 {len(detections)}个目标")
    for i,det in enumerate(detections,1):
        print(f"#{i} {det['class_name']} 置信度：{det['confidence']:.2f} 框：{det['bbox']}")

    # 保存 JSON
    if config['output'].get('save_json'):
        out_dir = config['output'].get('output_dir','output')
        os.makedirs(out_dir,exist_ok=True)
        jason_path = os.path.join(out_dir,'detections.json')
        data ={
            'image_path': img_path,
            'timestamp': datetime.now().isoformat(),
            'detections': detections
        }
        with open(jason_path,'w') as f:
            json.dump(data,f,indent=2,default=str)
        print(f"JSON结果已保存至：{jason_path}")
    # 绘制
    annotated = visualizer.deaw(img,detections)
    if config['output'].get('save_json'):
       out_dir = config['output'].get('output_dir','output')
       os.makedirs(out_dir,exist_ok=True)
       save_path = os.path.join(out_dir,"detected.jpg")
       cv2.imwrite(save_path,annotated)
       print(f"标注图像已保存至：{save_path}")

    if config['output'].get('show'):
        cv2.imshow('Result',annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

