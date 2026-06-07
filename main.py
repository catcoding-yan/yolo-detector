import json
import sys
from detector.yolo_detector import YOLODetector
from detector.visualizer import Visualizer
from pipelines.image_pipeline import run_image_pipeline
from pipelines.video_pipeline import run_video_pipeline

def load_config(path="config/default.json"):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError(f"配置文件内容不是字典，而是 {type(config)}，请检查 JSON 格式")
        return config
    except FileNotFoundError:
        print(f"错误：找不到配置文件 {path}，请确认文件存在")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"JSON 格式错误：{e}")
        sys.exit(1)


def main():
            print(">>> 1. 开始加载配置...")  # 加入这一行
            config = load_config()

            print(">>> 2. 开始创建检测器 (这一步最慢)...")  # 加入这一行
            detector = YOLODetector(config)

            print(">>> 3. 检测器创建成功，准备打开摄像头...")  # 加入这一行
            visualizer = Visualizer()

            input_type = config.get("input", {}).get("type")
            if input_type in ("video", "webcam"):
                print(f">>> 4. 正在启动 {input_type} 流程...")  # 加入这一行
                run_video_pipeline(detector, visualizer, config)
            else:
                print(f"不支持的输入类型: {input_type}")



if __name__ == "__main__":
    main()