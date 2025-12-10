# 🔬 Bio-Medical Cell Detection System

> **基于 YOLOv8 与 Streamlit 的显微流式细胞智能计数平台**
> *An automated blood cell counting system for Bio-Medical applications.*

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-green)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## 📖 项目背景 (Background)
针对生物医药实验室人工计数红/白细胞（RBC/WBC）**耗时高、误差大**的痛点，本项目开发了一套端到端的自动化检测系统。
利用深度学习（Deep Learning）技术，实现了对显微镜影像中细胞的**实时识别、分类与计数**，并自动生成统计报告。

## ✨ 核心功能 (Key Features)
*   **🎯 高精度识别：** 基于 **YOLOv8** 进行迁移学习（Transfer Learning），验证集 mAP@50 达到 **92.9%**。
*   **🧹 数据自动化：** 内置 Python ETL 脚本，自动将 Pascal VOC (XML) 标注数据清洗并转换为 YOLO 格式。
*   **📊 可视化交互：** 使用 **Streamlit** 搭建 Web 仪表盘，支持图片拖拽上传、实时推理与图表分析。
*   **📑 报告导出：** 自动统计细胞数量，支持一键导出 CSV 检测报告。

## 📸 效果演示 (Demo)
> **Input:** 显微镜原始图像 -> **Output:** 包含类别与置信度的检测图 + 统计报表

## 🛠️ 快速开始 (Quick Start)

### 1. 环境准备
```bash
# 克隆项目
git clone https://github.com/Y1fe1-Yang/Bio-Medical-Cell-Detection.git
cd Bio-Medical-Cell-Detection

# 安装依赖
pip install -r requirements.txt
2. 启动系统
code
Bash
streamlit run app.py
📂 项目结构
app.py: Streamlit 前端交互主程序
xml2yolo.py: 数据清洗与格式转换脚本
train_bccd.py: 模型训练脚本
runs/: 存放训练好的模型权重 (best.pt)
Created by Yifei Yang | 2025