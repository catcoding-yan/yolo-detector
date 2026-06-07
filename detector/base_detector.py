from abc import ABC, abstractmethod
class BaseDetector(ABC):
    def __init__(self,config):
        self.config = config
        self.load_model()

        @abstractmethod
        def load_model(self):
            """加载模型并解析目标类别"""
            pass

        @abstractmethod
        def detect(self,image):
            """
                   输入: BGR图像 (numpy array)
                   返回: list[dict], 每个dict包含:
                         class_id, class_name, bbox, center, width, height, area, confidence
                   """
            pass

