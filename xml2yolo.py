import os
import random
import shutil
import xml.etree.ElementTree as ET

# --- 配置区域 ---
# 你的原始数据在哪
RAW_DIR = "BCCD_Raw/BCCD"
# 你想把清洗好的数据存哪
OUTPUT_DIR = "datasets/BCCD_YOLO"
# 类别名称 (必须和xml里的一致)
CLASSES = ["RBC", "WBC", "Platelets"]


def convert(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)


def convert_annotation(image_id):
    in_file = open(f"{RAW_DIR}/Annotations/{image_id}.xml")
    out_file = open(f"{OUTPUT_DIR}/labels/{image_id}.txt", "w")
    tree = ET.parse(in_file)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    for obj in root.findall("object"):
        cls = obj.find("name").text
        if cls not in CLASSES:
            continue
        cls_id = CLASSES.index(cls)
        xmlbox = obj.find("bndbox")
        b = (
            float(xmlbox.find("xmin").text),
            float(xmlbox.find("xmax").text),
            float(xmlbox.find("ymin").text),
            float(xmlbox.find("ymax").text),
        )
        bb = convert((w, h), b)
        out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + "\n")
    in_file.close()
    out_file.close()


# --- 主逻辑 ---
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(f"{OUTPUT_DIR}/images/train")
os.makedirs(f"{OUTPUT_DIR}/images/val")
os.makedirs(f"{OUTPUT_DIR}/labels/train")
os.makedirs(f"{OUTPUT_DIR}/labels/val")

# 获取所有图片ID
ids = [f[:-4] for f in os.listdir(f"{RAW_DIR}/Annotations") if f.endswith(".xml")]
random.shuffle(ids)
split_index = int(len(ids) * 0.8)  # 80% 训练
train_ids = ids[:split_index]
val_ids = ids[split_index:]

print(f">>> 找到 {len(ids)} 个样本，开始转换...")

for image_id in train_ids:
    shutil.copy(f"{RAW_DIR}/JPEGImages/{image_id}.jpg", f"{OUTPUT_DIR}/images/train/{image_id}.jpg")
    convert_annotation(image_id)
    # 移动生成的label到对应目录
    shutil.move(f"{OUTPUT_DIR}/labels/{image_id}.txt", f"{OUTPUT_DIR}/labels/train/{image_id}.txt")

for image_id in val_ids:
    shutil.copy(f"{RAW_DIR}/JPEGImages/{image_id}.jpg", f"{OUTPUT_DIR}/images/val/{image_id}.jpg")
    convert_annotation(image_id)
    shutil.move(f"{OUTPUT_DIR}/labels/{image_id}.txt", f"{OUTPUT_DIR}/labels/val/{image_id}.txt")

print(">>> 转换完成！数据已存入 datasets/BCCD_YOLO 文件夹")
