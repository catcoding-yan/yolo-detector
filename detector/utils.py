import json

def load_coco_classes(path="config/coco_classes.json"):
    with open(path, "r") as f: # JSON的key是字符串，转成int
       return {int(k):v for k,v in json.load(f).items()}
