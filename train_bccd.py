from ultralytics import YOLO

# 加载模型
model = YOLO("yolov8n.pt")

# 开始训练
# epochs=20 -> 细胞比较密集，多练几轮效果才好
# batch=8 -> 显微镜图片可能较大，如果电脑卡就把这个数字改小
model.train(data="bccd.yaml", epochs=20, imgsz=640, batch=8)
