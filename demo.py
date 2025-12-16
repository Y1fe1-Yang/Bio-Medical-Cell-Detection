from ultralytics import YOLO

# 1. 加载模型 (第一次运行会自动下载 yolov8n.pt 这个6MB的小文件)
model = YOLO("yolov8n.pt")

# 2. 预测一张网上的公交车图片
# save=True 会把结果保存下来，show=True 会尝试直接弹窗显示
model.predict("https://ultralytics.com/images/bus.jpg", save=True)
