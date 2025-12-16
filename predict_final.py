import os
import random

from ultralytics import YOLO

# 1. 载入你刚才练出来的“满级大脑”
# 注意：如果你跑了好几次，请确认路径是 train 还是 train2
model_path = "runs/detect/train/weights/best.pt"
model = YOLO(model_path)

# 2. 随机抽一张“验证集”里的图片来考试
# 我们去刚才生成的 datasets/BCCD_YOLO/images/val 文件夹里抓一张图
val_images_path = "datasets/BCCD_YOLO/images/val"
random_img = random.choice(os.listdir(val_images_path))
img_path = os.path.join(val_images_path, random_img)

print(f">>> 正在预测这张图: {img_path}")

# 3. 预测并弹窗显示
# conf=0.5 意思是：只有置信度大于50%才画框
model.predict(img_path, save=True, show=True, conf=0.5)

print(">>> 预测结束！去 runs/detect/predict 文件夹看高清大图！")
