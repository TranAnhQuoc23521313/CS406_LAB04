import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2, ResNet50, VGG16
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
import time
import pandas as pd

# --- 1. Cấu hình các tham số và hằng số ---
MODEL_DIR = "Saved_model_trained"
TARGET_SIZE = (224, 224) 
CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
EXPECTED_CLASSES = len(CLASS_NAMES)

MODEL_COLORS = {
    "MobileNetV2": "#F7DC6F", 
    "ResNet50": "#76D7C4",    
    "VGG16": "#FF7F50",       
}

BAR_COLORS = [MODEL_COLORS[name] for name in MODEL_COLORS.keys()]


# Tên mô hình, đường dẫn trọng số (.h5), hàm preprocessing và Base Model
MODEL_CONFIGS = {
    "MobileNetV2": {
        "weights_path": os.path.join(MODEL_DIR, "mobilenetv2", "mobilenetv2.weights.h5"), 
        "preprocess": mobilenetv2_preprocess,
        "base_model_func": MobileNetV2,
    },
    "ResNet50": {
        "weights_path": os.path.join(MODEL_DIR, "resnet50", "resnet50.weights.h5"),
        "preprocess": resnet50_preprocess,
        "base_model_func": ResNet50,
    },
    "VGG16": {
        "weights_path": os.path.join(MODEL_DIR, "vgg16", "vgg16.weights.h5"),
        "preprocess": vgg16_preprocess,
        "base_model_func": VGG16,
    },
}

# --- 2. Hàm Tái tạo Cấu trúc và Tải Trọng số ---

def build_model_architecture(base_model_func, input_shape, num_classes):
    """Tái tạo kiến trúc mô hình đã train (Base Model + Head)."""
    base_model = base_model_func(
        weights='imagenet',
        include_top=False,  
        input_shape=input_shape
    )
    base_model.trainable = False 
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    preds = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=preds)
    return model

@st.cache_resource
def load_all_models_weights():
    """Tái tạo cấu trúc, tải trọng số và lưu vào cache."""
    for name, config in MODEL_CONFIGS.items():
        weights_path = config["weights_path"]
        
        try:
            st.sidebar.markdown(f"---")
            st.sidebar.markdown(f"**Tải {name}**:")
            with st.spinner(f"Đang xây dựng cấu trúc và tải trọng số {name}..."):
                
                model = build_model_architecture(
                    config["base_model_func"], 
                    (TARGET_SIZE[0], TARGET_SIZE[1], 3), 
                    EXPECTED_CLASSES
                )
                
                try:
                    model.load_weights(weights_path)
                    config["model"] = model
                    st.sidebar.success(f"✅ Đã tải thành công")
                except Exception as e:
                    st.sidebar.error(f"❌ Lỗi tải weights: {os.path.basename(weights_path)} - {e}")
                    config["model"] = None
                    continue

        except Exception as e:
            st.sidebar.error(f"❌ Lỗi xây dựng mô hình {name}: {e}")
            config["model"] = None
            
    return MODEL_CONFIGS

# Tải và xây dựng tất cả mô hình
all_model_configs = load_all_models_weights()

# --- 3. Hàm Dự đoán và So sánh Chỉ số ---

def run_and_compare_prediction(img, configs, target_size, class_names):
    """Chạy dự đoán trên tất cả mô hình và thu thập kết quả."""
    results = {}
    
    for name, config in configs.items():
        model = config.get("model")
        preprocess_func = config["preprocess"]
        
        if model is None:
            results[name] = {"confidence": 0, "class": "Lỗi", "inference_time": 0}
            continue
            
        start_time = time.time()
        
        img_resized = img.resize(target_size)
        img_array = image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        processed_img_array = preprocess_func(img_array)

        predictions = model.predict(processed_img_array, verbose=0)[0]
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        p_best = np.max(predictions)
        predicted_index = np.argmax(predictions)
        
        results[name] = {
            "confidence": p_best,
            "class": class_names[predicted_index],
            "inference_time": inference_time,
        }
    return results

# --- 4. Hàm Vẽ Biểu đồ Matplotlib ---

def plot_comparison_chart(comparison_results):
    """Tạo và trả về danh sách các Figure Matplotlib cho Confidence và Inference Time."""
    
    model_names = list(comparison_results.keys())
    
    # 1. Chuẩn bị dữ liệu
    confidences = [r["confidence"] for r in comparison_results.values()]
    inference_times = [r["inference_time"] * 1000 for r in comparison_results.values()] # Chuyển sang miligiây (ms)

    figures = []
    
    # Định nghĩa cấu hình cho từng biểu đồ
    chart_configs = [
        {"data": confidences, "title": "1. Xác suất Cao nhất (Confidence)", "unit": ""}, 
        {"data": inference_times, "title": "2. Thời gian Dự đoán (Inference Time)", "unit": " ms"}, 
    ]
    
    # Cấu hình Matplotlib cho nền tối
    plt.rcParams.update({
        'figure.facecolor': '#0E1117',  
        'axes.facecolor': '#0E1117',    
        'text.color': 'white',
        'axes.labelcolor': 'white',
        'xtick.color': 'white',
        'ytick.color': 'white',
        'axes.edgecolor': '#444444',    
        'grid.color': '#222222',
    })
    
    for config in chart_configs:
        fig, ax = plt.subplots(figsize=(8, 4))
        
        data = config["data"]
        
        bars = ax.bar(model_names, data, color=BAR_COLORS)
        
        ax.set_title(config['title'], color='white', fontsize=14)
        ax.set_ylabel(config["title"].split('. ')[-1] + config["unit"], fontsize=11)
        
        max_val = max(data) if data else 1
        y_limit = 1.05 if "Confidence" in config["title"] else max_val * 1.2
        ax.set_ylim(0, y_limit)
        
        # Thêm giá trị lên trên mỗi cột
        for bar, val in zip(bars, data):
            display_val = f'{val:.4f}' if config["unit"] == "" else f'{val:.2f}'
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
                    f'{display_val}{config["unit"].replace(" ", "")}',
                    ha='center', va='bottom', fontsize=10, color='white')
        
        plt.tight_layout()
        figures.append(fig)
        
    plt.rcParams.update(plt.rcParamsDefault) 
    
    return figures

# --- 5. Giao diện Streamlit ---

st.set_page_config(
    page_title="Model Deployment Keras",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Triển khai và So sánh các mô hình VGG16, ResNet50, MobileNetV2")

# Vùng tải ảnh lên
uploaded_file = st.file_uploader(
    "1. Tải lên một hình ảnh để so sánh các mô hình:", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("Hình ảnh Đầu vào")
            st.image(img, caption='Hình ảnh được tải lên', use_container_width=True) 
            
            if st.button("Chạy So sánh Dự đoán", type="primary"):
                with st.spinner("Đang chạy dự đoán và so sánh 3 mô hình..."):
                    comparison_results = run_and_compare_prediction(
                        img, 
                        all_model_configs, 
                        TARGET_SIZE, 
                        CLASS_NAMES
                    )
                st.session_state['comparison_results'] = comparison_results
            
        with col2:
            st.subheader("Bảng Kết quả Dự đoán")
            
            if 'comparison_results' in st.session_state:
                
                results_df = {
                    "Mô hình": [],
                    "Lớp Dự đoán": [],
                    "Xác suất (Conf.)": [],
                    "Inference Time": []
                }
                
                for name, res in st.session_state['comparison_results'].items():
                    results_df["Mô hình"].append(f"<span style='color:{MODEL_COLORS[name]}'>{name}</span>")
                    results_df["Lớp Dự đoán"].append(res["class"])
                    results_df["Xác suất (Conf.)"].append(f"{res['confidence']*100:.2f}%")
                    results_df["Inference Time"].append(f"{res['inference_time']*1000:.2f} ms") 
                
                df_html = pd.DataFrame(results_df).to_html(escape=False, index=False)
                st.markdown(df_html, unsafe_allow_html=True) 
                
                # Biểu đồ Matplotlib (Tách thành các biểu đồ độc lập)
                st.subheader("Biểu đồ So sánh Chỉ số Đánh giá")
                
                figures = plot_comparison_chart(st.session_state['comparison_results'])
                
                for fig in figures:
                    st.pyplot(fig)
                    plt.close(fig) 

    except Exception as e:
        st.error(f"Lỗi xử lý hình ảnh hoặc so sánh: {e}")