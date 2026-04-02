import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Chest X-ray AI Classifier",
    page_icon="🩻",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

st.write("BASE_DIR:", BASE_DIR)
st.write("MODEL_DIR exists:", os.path.exists(MODEL_DIR))
st.write("Files inside model folder:", os.listdir(MODEL_DIR) if os.path.exists(MODEL_DIR) else "No model folder")

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "xray_model.h5")

    st.write("Loading model from:", MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}")
        st.stop()

    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# -----------------------------
# Class Labels
# IMPORTANT:
# Match this with your training folder order
# -----------------------------
CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

# If your folder order was different, change above accordingly.

# -----------------------------
# Image Preprocessing
# -----------------------------
def preprocess_image(uploaded_image):
    # Open image
    image = Image.open(uploaded_image).convert("L")  # grayscale
    image = image.resize((150, 150))  # same as training
    
    # Convert to numpy
    img_array = np.array(image).astype("float32")
    
    # Normalize
    img_array = img_array / 255.0
    
    # Reshape to model input
    img_array = np.expand_dims(img_array, axis=-1)  # (150,150,1)
    img_array = np.expand_dims(img_array, axis=0)   # (1,150,150,1)

    return image, img_array

# -----------------------------
# Prediction Function
# -----------------------------
def predict_xray(img_array):
    prediction = model.predict(img_array)[0]
    predicted_index = np.argmax(prediction)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(prediction[predicted_index]) * 100

    confidence_scores = {
        CLASS_NAMES[i]: float(prediction[i]) * 100 for i in range(len(CLASS_NAMES))
    }

    return predicted_class, confidence, confidence_scores

# -----------------------------
# Custom Styling
# -----------------------------
st.markdown("""
    <style>
        .main-title {
            font-size: 2.3rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.2rem;
        }
        .sub-text {
            font-size: 1rem;
            color: #475569;
            margin-bottom: 1.5rem;
        }
        .result-card {
            padding: 1.2rem;
            border-radius: 16px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            box-shadow: 0 4px 14px rgba(0,0,0,0.04);
        }
        .prediction-label {
            font-size: 1.3rem;
            font-weight: 700;
            color: #111827;
        }
        .confidence-text {
            font-size: 1rem;
            color: #334155;
        }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">Chest X-ray Disease Classification</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-text">Upload a chest X-ray image to classify it into COVID, Lung Opacity, Normal, or Viral Pneumonia.</div>',
    unsafe_allow_html=True
)

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1.1])

    with col1:
        original_image, processed_image = preprocess_image(uploaded_file)
        st.image(original_image, caption="Uploaded X-ray", use_container_width=True)

    with col2:
        with st.spinner("Analyzing X-ray..."):
            predicted_class, confidence, confidence_scores = predict_xray(processed_image)

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="prediction-label">Prediction: {predicted_class}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="confidence-text">Confidence: {confidence:.2f}%</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Confidence Scores")
        for label, score in confidence_scores.items():
            st.progress(min(int(score), 100))
            st.write(f"**{label}**: {score:.2f}%")

        st.markdown("---")
        st.info("This tool is for screening/demo purposes only and should not replace professional medical diagnosis.")