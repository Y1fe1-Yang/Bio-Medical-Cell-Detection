import os
import csv
from ultralytics import YOLO

# 1. 加载模型
model = YOLO('runs/detect/train/weights/best.pt')

# 2. 指定要检测的图片文件夹 (这里我们检测验证集的所有图片)
source_dir = 'datasets/BCCD_YOLO/images/val'
output_csv = 'cell_counts.csv'

print(f">>> 开始批量检测 {source_dir} 下的图片...")

# 3. 创建 CSV 文件并写入表头
with open(output_csv, mode='w', newline='') as f:
    writer = csv.writer(f)
    # 表头：文件名, 红细胞数, 白细胞数, 血小板数, 总数
    writer.writerow(['Image_Name', 'RBC_Count', 'WBC_Count', 'Platelets_Count', 'Total'])

    # 4. 遍历文件夹里的每一张图
    # stream=True 防止内存爆炸
    results = model.predict(source_dir, save=False, stream=True, conf=0.5)

    for result in results:
        # 获取文件名
        file_name = os.path.basename(result.path)
        
        # 初始化计数器
        counts = {'RBC': 0, 'WBC': 0, 'Platelets': 0}
        
        # 获取检测到的类别 ID (0, 1, 2)
        # result.boxes.cls 是一个包含所有检测框类别的列表
        det_classes = result.boxes.cls.cpu().numpy()
        
        # 开始数数
        for cls_id in det_classes:
            class_name = model.names[int(cls_id)] # 把 ID 0 变成 'RBC'
            if class_name in counts:
                counts[class_name] += 1
        
        # 写入这一行数据
        total = counts['RBC'] + counts['WBC'] + counts['Platelets']
        print(f"处理: {file_name} -> RBC:{counts['RBC']}, WBC:{counts['WBC']}")
        
        writer.writerow([file_name, counts['RBC'], counts['WBC'], counts['Platelets'], total])

print(f"\n>>> 搞定！所有统计结果已保存到 {output_csv}")
print(">>> 你可以用 Excel 打开这个文件查看！")