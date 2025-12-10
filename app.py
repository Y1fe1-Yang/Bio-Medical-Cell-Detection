import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import io

# --- 1. 页面配置 ---
st.set_page_config(page_title="智能血细胞分析系统", layout="wide")
st.title("🔬 Bio-AI: 智能血细胞自动计数平台")
st.markdown("---")

# --- 2. 加载侧边栏 & 模型 ---
st.sidebar.header("控制面板")
confidence = st.sidebar.slider("置信度阈值 (Confidence)", 0.0, 1.0, 0.5)

# 加载你的训练模型 (注意路径！)
# 这里的路径要是你真实存在的 best.pt 路径
model_path = 'runs/detect/train/weights/best.pt' 

try:
    model = YOLO(model_path)
    st.sidebar.success("✅ 模型加载成功")
except Exception as e:
    st.sidebar.error(f"模型加载失败: {e}")
    st.stop()

# --- 3. 核心功能区 ---
uploaded_file = st.file_uploader("请上传显微镜图像 (JPG/PNG)...", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    # A. 显示原图
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("原始图像")
        st.image(image, use_container_width=True)

    # B. 执行推理
    with st.spinner('AI 正在分析细胞...'):
        # 这里的 conf=confidence 就是用侧边栏滑块的值
        results = model.predict(image, conf=confidence)
        
        # 拿到画好框的图
        res_plotted = results[0].plot()
        
        # 统计数量
        counts = {'RBC': 0, 'WBC': 0, 'Platelets': 0}
        det_classes = results[0].boxes.cls.cpu().numpy()
        for cls_id in det_classes:
            class_name = model.names[int(cls_id)]
            if class_name in counts:
                counts[class_name] += 1
        
    # C. 显示结果图
    with col2:
        st.subheader("AI 检测结果")
        st.image(res_plotted, use_container_width=True, caption=f"检测到: {len(det_classes)} 个目标")

    # --- 4. 数据可视化仪表盘 ---
    st.markdown("---")
    st.subheader("📊 细胞计数统计报告")
    
    # 准备数据表格
    df = pd.DataFrame([counts])
    
    # 左边放表格，右边放柱状图
    m1, m2 = st.columns([1, 2])
    with m1:
        st.dataframe(df.T.rename(columns={0: '数量'})) # 转置一下好看
    with m2:
        st.bar_chart(df.T)

    # --- 5. 导出报告 ---
    # 这里我们做一个简单的文本报告下载
    report_text = f"Image Name: {uploaded_file.name}\nRBC: {counts['RBC']}\nWBC: {counts['WBC']}\nPlatelets: {counts['Platelets']}"
    st.download_button(
        label="📥 下载 CSV 报告",
        data=df.to_csv(index=False).encode('utf-8'),
        file_name='cell_report.csv',
        mime='text/csv',
    )