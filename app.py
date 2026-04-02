import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import tensorflow.keras as K
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt
import io
import os
import json
import smtplib
import ssl
import pandas as pd

from pathlib import Path
from PIL import Image
from datetime import datetime
from email.message import EmailMessage
from tensorflow.keras.models import Model

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

# ============================================================
# APP CONFIG
# ============================================================
st.set_page_config(
    page_title="AI Medical Imaging Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PATHS & STORAGE
# ============================================================
DATA_DIR = "data"
MODEL_DIR = "model"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DOCTORS_FILE = os.path.join(DATA_DIR, "doctors.json")
PATIENTS_FILE = os.path.join(DATA_DIR, "patients.json")
REPORTS_FILE = os.path.join(DATA_DIR, "reports.json")

XRAY_MODEL_PATH = os.path.join(MODEL_DIR, "xray_classifier.keras")
MRI_MODEL_PATH = os.path.join(MODEL_DIR, "mri.keras")

# ============================================================
# HELPERS - JSON
# ============================================================
def load_json(path, default=None):
    if default is None:
        default = []
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(default, f, indent=2)
        return default
    with open(path, "r") as f:
        try:
            return json.load(f)
        except:
            return default

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

# Initialize files if missing
if not os.path.exists(DOCTORS_FILE):
    save_json(DOCTORS_FILE, [])
if not os.path.exists(PATIENTS_FILE):
    save_json(PATIENTS_FILE, [])
if not os.path.exists(REPORTS_FILE):
    save_json(REPORTS_FILE, [])

# ============================================================
# SESSION STATE
# ============================================================
def init_session():
    defaults = {
        "doctor_logged_in": False,
        "doctor_info": None,
        "patient_info_saved": False,
        "patient_info": None,
        "selected_patient_id": None,
        "last_pdf_bytes": None,
        "last_pdf_name": None,
        "last_report_record": None
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1350px;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #475569;
        font-size: 1rem;
        margin-bottom: 1.2rem;
    }

    .card {
        background: #ffffff;
        padding: 18px 20px;
        border-radius: 18px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 0.8rem;
    }

    .small-muted {
        color: #64748b;
        font-size: 0.92rem;
    }

    .stButton>button, .stDownloadButton>button, div[data-testid="stFormSubmitButton"] > button {
        border-radius: 12px;
        padding: 0.72rem 1rem;
        border: 1px solid #0f172a;
        font-weight: 600;
        background: #0f172a;
        color: white;
        transition: all 0.2s ease;
    }

    .stButton>button:hover, .stDownloadButton>button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: #1e293b;
        border-color: #1e293b;
        color: white;
    }

    .result-box {
        padding: 18px 20px;
        border-radius: 18px;
        border: 1px solid #e2e8f0;
        background: #ffffff;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
    }

    /* ---------------- LOGIN PAGE ---------------- */

    .login-wrapper {
        min-height: 82vh;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 20px 0 10px 0;
    }

    .login-shell {
        width: 100%;
        max-width: 1120px;
        display: grid;
        grid-template-columns: 1.1fr 0.9fr;
        gap: 24px;
        align-items: stretch;
    }

    .login-brand-panel {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border-radius: 28px;
        padding: 42px 38px;
        color: white;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.18);
        min-height: 560px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    .brand-badge {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(255,255,255,0.10);
        color: #e2e8f0;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 18px;
        width: fit-content;
        border: 1px solid rgba(255,255,255,0.12);
    }

    .brand-title {
        font-size: 2.7rem;
        font-weight: 800;
        line-height: 1.08;
        margin-bottom: 14px;
        letter-spacing: -0.5px;
    }

    .brand-title .accent {
        color: #38bdf8;
    }

    .brand-sub {
        font-size: 1.03rem;
        color: #cbd5e1;
        line-height: 1.75;
        max-width: 92%;
    }

    .feature-stack {
        display: grid;
        gap: 14px;
        margin-top: 26px;
    }

    .feature-item {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 18px;
        padding: 14px 16px;
    }

    .feature-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 4px;
    }

    .feature-text {
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.55;
    }

    .login-card {
        background: #ffffff;
        border-radius: 28px;
        padding: 38px 34px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
        min-height: 560px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .login-top-badge {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 16px;
        width: fit-content;
        border: 1px solid #dbeafe;
    }

    .login-title {
        font-size: 2rem;
        font-weight: 750;
        color: #0f172a;
        margin-bottom: 10px;
        line-height: 1.15;
    }

    .login-subtitle {
        color: #64748b;
        font-size: 0.98rem;
        line-height: 1.7;
        margin-bottom: 24px;
    }

    .login-footer-note {
        margin-top: 18px;
        color: #64748b;
        font-size: 0.88rem;
        line-height: 1.6;
    }

    @media (max-width: 980px) {
        .login-shell {
            grid-template-columns: 1fr;
        }

        .login-brand-panel,
        .login-card {
            min-height: auto;
        }

        .brand-title {
            font-size: 2.2rem;
        }
    }
</style>
""", unsafe_allow_html=True)
# ============================================================
# AUTH
# ============================================================
def authenticate_doctor(email, password):
    doctors = load_json(DOCTORS_FILE, [])
    for doc in doctors:
        if doc["email"].strip().lower() == email.strip().lower() and doc["password"] == password:
            return doc
    return None

def login_screen():
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1.2, 1])

    with c2:
        st.markdown("""
        <div style="
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-radius:20px;
            padding:30px 28px 22px 28px;
            box-shadow:0 8px 24px rgba(15,23,42,0.06);
            text-align:center;
            margin-top:20px;
            margin-bottom:18px;
        ">
            <div style="
                font-size:2rem;
                font-weight:700;
                color:#0f172a;
                margin-bottom:8px;
            ">
                Health<span style="color:#2563eb;">+</span>Care
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
        with st.form("doctor_login_form"):
            email = st.text_input("Doctor Email", placeholder="Enter your registered email")
            password = st.text_input("Password", type="password", placeholder="Enter your password")

            submitted = st.form_submit_button("Login", use_container_width=True)

            if submitted:
                doctor = authenticate_doctor(email, password)
                if doctor:
                    st.session_state.doctor_logged_in = True
                    st.session_state.doctor_info = doctor
                    st.success(f"Welcome, {doctor['name']}")
                    st.rerun()
                else:
                    st.error("Invalid doctor credentials.")

        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
        st.caption("Restricted access for authorized doctors only.")
# ============================================================
# EMAIL
# ============================================================
def send_email_with_report(to_email, subject, body, pdf_bytes, pdf_filename):
    sender_email = st.secrets["EMAIL_USER"]
    sender_password = st.secrets["EMAIL_PASS"]

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = to_email
    msg.set_content(body)

    msg.add_attachment(
        pdf_bytes,
        maintype="application",
        subtype="pdf",
        filename=pdf_filename
    )

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(sender_email, sender_password)
        server.send_message(msg)

# ============================================================
# PATIENT FORM
# ============================================================
def patient_management():
    st.markdown("## 👤 Patient Management")

    doctor_id = st.session_state.doctor_info["doctor_id"]
    patients = load_json(PATIENTS_FILE, [])
    my_patients = [p for p in patients if p["doctor_id"] == doctor_id]

    # ---------------------------
    # Current Selected Patient
    # ---------------------------
    if st.session_state.patient_info_saved and st.session_state.patient_info:
        p = st.session_state.patient_info
        st.markdown(f"""
        <div style="
            padding: 16px 18px;
            border-radius: 16px;
            border: 1px solid rgba(128,128,128,0.25);
            background: rgba(127,127,127,0.06);
            margin-bottom: 18px;
        ">
            <div style="font-size: 1rem; font-weight: 600; margin-bottom: 6px;">
                Current Selected Patient
            </div>
            <div style="font-size: 0.95rem; line-height: 1.7;">
                <strong>{p['name']}</strong> &nbsp; | &nbsp;
                <strong>Age:</strong> {p['age']} &nbsp; | &nbsp;
                <strong>Phone:</strong> {p['phone']} &nbsp; | &nbsp;
                <strong>Email:</strong> {p['email']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Clear Selected Patient"):
            st.session_state.patient_info = None
            st.session_state.patient_info_saved = False
            st.session_state.selected_patient_id = None
            st.rerun()
    else:
        st.info("No patient selected yet. You can add a new patient or choose an existing one below.")

    st.divider()

    # ---------------------------
    # Add New Patient
    # ---------------------------
    st.markdown("### Add New Patient")

    with st.form("patient_info_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            patient_name = st.text_input("Patient Name")
            patient_age = st.number_input("Age", min_value=0, max_value=120, step=1)
        with c2:
            patient_phone = st.text_input("Phone Number")
            patient_email = st.text_input("Email Address")

        submitted = st.form_submit_button("Save Patient")

    if submitted:
        if not patient_name.strip():
            st.error("Patient name is required.")
        elif not patient_email.strip():
            st.error("Patient email is required.")
        else:
            existing = None
            for p in my_patients:
                if (
                    p["email"].strip().lower() == patient_email.strip().lower()
                    or (patient_phone.strip() and p["phone"].strip() == patient_phone.strip())
                ):
                    existing = p
                    break

            if existing:
                st.warning("Patient already exists. Selected existing patient instead.")
                st.session_state.patient_info = existing
                st.session_state.patient_info_saved = True
                st.session_state.selected_patient_id = existing["patient_id"]
                st.rerun()
            else:
                patient_record = {
                    "patient_id": f"PAT{datetime.now().strftime('%Y%m%d%H%M%S')}",
                    "name": patient_name.strip(),
                    "age": int(patient_age),
                    "phone": patient_phone.strip(),
                    "email": patient_email.strip(),
                    "doctor_id": doctor_id,
                    "doctor_name": st.session_state.doctor_info["name"],
                    "created_at": datetime.now().isoformat()
                }

                patients.append(patient_record)
                save_json(PATIENTS_FILE, patients)

                st.session_state.patient_info = patient_record
                st.session_state.patient_info_saved = True
                st.session_state.selected_patient_id = patient_record["patient_id"]

                st.success("Patient saved and selected successfully.")
                st.rerun()

    st.divider()

    # ---------------------------
    # Existing Patients
    # ---------------------------
    st.markdown("### Existing Patients")

    if not my_patients:
        st.warning("No patients found yet. Add your first patient above.")
        return

    search = st.text_input(
        "Search patient by name, email, or phone",
        key="patient_search"
    ).strip().lower()

    filtered_patients = []
    for p in my_patients:
        searchable = f"{p['name']} {p['email']} {p['phone']}".lower()
        if search in searchable:
            filtered_patients.append(p)

    if not filtered_patients:
        st.warning("No patients match your search.")
        return

    patient_options = {
        f"{p['name']} | Age {p['age']} | {p['email']}": p for p in filtered_patients
    }

    selected_label = st.selectbox(
        "Select Existing Patient",
        options=list(patient_options.keys()),
        key="patient_selector"
    )

    c1, c2 = st.columns([1, 4])

    with c1:
        if st.button("Use Selected Patient"):
            selected_patient = patient_options[selected_label]
            st.session_state.patient_info = selected_patient
            st.session_state.patient_info_saved = True
            st.session_state.selected_patient_id = selected_patient["patient_id"]
            st.success(f"Selected patient: {selected_patient['name']}")
            st.rerun()

def show_selected_patient_banner():
    if st.session_state.patient_info_saved and st.session_state.patient_info:
        p = st.session_state.patient_info
        st.markdown(f"""
        <div style="
            padding: 14px 16px;
            border-radius: 14px;
            border: 1px solid rgba(128,128,128,0.25);
            background: rgba(127,127,127,0.08);
            margin-bottom: 16px;
        ">
            <div style="font-size: 0.95rem; line-height: 1.7;">
                <strong>Selected Patient:</strong> {p['name']} &nbsp; | &nbsp;
                <strong>Age:</strong> {p['age']} &nbsp; | &nbsp;
                <strong>Phone:</strong> {p['phone']} &nbsp; | &nbsp;
                <strong>Email:</strong> {p['email']}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("No patient selected. Please go to Patient Management tab first.")
# ============================================================
# MODEL LOADERS
# ============================================================
@st.cache_resource(show_spinner="Loading Chest X-ray AI model...")
def load_xray_model():
    tf.keras.mixed_precision.set_global_policy("float32")
    return tf.keras.models.load_model(XRAY_MODEL_PATH)

@st.cache_resource(show_spinner=False)
def get_xray_extractor(_model):
    mobilenet = None
    for layer in _model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            mobilenet = layer
            break

    if mobilenet is None:
        raise ValueError("Could not find MobileNet backbone in X-ray model.")

    for name in ["block_13_expand_relu", "out_relu", "Conv_1"]:
        try:
            target = mobilenet.get_layer(name)
            return tf.keras.Model(inputs=mobilenet.input,
                                  outputs=target.output,
                                  name="extractor"), name
        except ValueError:
            continue

    raise ValueError("Could not find a valid extractor layer for X-ray model.")

@st.cache_resource(show_spinner="Loading Brain MRI AI model...")
def load_mri_model():
    tf.keras.mixed_precision.set_global_policy("float32")
    return tf.keras.models.load_model(MRI_MODEL_PATH)

# ============================================================
# CHEST X-RAY CONFIG
# ============================================================
XRAY_IMG_SIZE = (224, 224)
XRAY_CLASSES = ["COVID-19", "Lung Opacity", "Normal", "Viral Pneumonia"]
XRAY_CLASS_COLORS = ["#E53935", "#FB8C00", "#43A047", "#8E24AA"]
XRAY_NORMAL_IDX = 2
TOP_K = 30

XRAY_DESCRIPTIONS = {
    "COVID-19": "Ground-glass opacities and bilateral infiltrates consistent with COVID-19 pneumonia.",
    "Lung Opacity": "Non-specific haziness detected in lung fields — may indicate infection, fluid, or other pathology.",
    "Normal": "No significant abnormalities detected. Lung fields appear clear.",
    "Viral Pneumonia": "Interstitial infiltrates and consolidation patterns consistent with viral pneumonia.",
}

XRAY_SEVERITY_COLOR = {
    "COVID-19": "#E53935",
    "Lung Opacity": "#FB8C00",
    "Normal": "#43A047",
    "Viral Pneumonia": "#8E24AA",
}

DATA_DIR_XRAY = "./COVID-19_Radiography_Dataset"

# ============================================================
# MRI CONFIG
# ============================================================
MRI_IMG_SIZE = (240, 240)
MRI_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
MRI_CLASS_COLORS = ["#E53935", "#FB8C00", "#43A047", "#8E24AA"]
MRI_NORMAL_IDX = 2

MRI_DESCRIPTIONS = {
    "glioma": "MRI features are most consistent with Glioma.",
    "meningioma": "MRI features are most consistent with Meningioma.",
    "notumor": "No tumor-like pattern detected in the uploaded MRI.",
    "pituitary": "MRI features are most consistent with Pituitary tumor."
}

MRI_SEVERITY_COLOR = {
    "glioma": "#E53935",
    "meningioma": "#FB8C00",
    "notumor": "#43A047",
    "pituitary": "#8E24AA",
}

# ============================================================
# SHARED HELPERS
# ============================================================
def np_to_png_bytes(img_np):
    pil_img = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf

def save_report_record(scan_type, prediction, confidence, uploaded_name):
    report_record = {
        "report_id": f"REP{datetime.now().strftime('%Y%m%d%H%M%S')}",
        "patient_id": st.session_state.patient_info["patient_id"],
        "patient_name": st.session_state.patient_info["name"],
        "doctor_id": st.session_state.doctor_info["doctor_id"],
        "doctor_name": st.session_state.doctor_info["name"],
        "scan_type": scan_type,
        "prediction": prediction,
        "confidence": float(confidence),
        "created_at": datetime.now().isoformat(),
        "file_name": f"report_{Path(uploaded_name).stem}.pdf"
    }

    reports = load_json(REPORTS_FILE, [])
    reports.append(report_record)
    save_json(REPORTS_FILE, reports)

    st.session_state.last_report_record = report_record

# ============================================================
# X-RAY FUNCTIONS
# ============================================================
def generate_lung_mask(img_u8):
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    blurred = cv2.GaussianBlur(eq, (7, 7), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=51, C=5
    )
    border = np.zeros_like(adaptive)
    mx, my = int(w * 0.08), int(h * 0.08)
    border[my:h-my, mx:w-mx] = 255
    adaptive = cv2.bitwise_and(adaptive, border)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    cl = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, k, iterations=3)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
    op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, k2, iterations=2)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(op, 8)
    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        bw_ = stats[i, cv2.CC_STAT_WIDTH]
        cx, cy = centroids[i]
        if area < h*w*0.02 or area > h*w*0.55:
            continue
        if bh / (bw_ + 1e-6) < 0.5:
            continue
        if cx < w*0.05 or cx > w*0.95 or cy > h*0.88:
            continue
        candidates.append((area, i))

    candidates.sort(reverse=True)
    lung_mask = np.zeros_like(gray, dtype=np.uint8)
    for _, li in candidates[:2]:
        lung_mask[labels == li] = 255

    if lung_mask.max() == 0:
        cv2.ellipse(lung_mask, (w//2, int(h*0.45)),
                    (int(w*0.38), int(h*0.38)), 0, 0, 360, 255, -1)

    contours, _ = cv2.findContours(lung_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros_like(lung_mask)
    for cnt in contours:
        cv2.drawContours(hull_mask, [cv2.convexHull(cnt)], -1, 255, cv2.FILLED)

    soft = cv2.GaussianBlur(hull_mask, (31, 31), 0)
    return soft.astype(np.float32) / 255.0

def get_lung_mask(filename, img_u8):
    fname = Path(filename).stem

    prefix_map = {
        "COVID": "COVID",
        "Lung_Opacity": "Lung_Opacity",
        "Normal": "Normal",
        "Viral Pneumonia": "Viral Pneumonia",
    }

    class_folder = None
    for prefix, folder in prefix_map.items():
        if fname.startswith(prefix):
            class_folder = folder
            break

    if class_folder:
        for ext in [".png", ".jpg"]:
            mask_path = Path(DATA_DIR_XRAY) / class_folder / "masks" / (fname + ext)
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, XRAY_IMG_SIZE)
                _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
                soft = cv2.GaussianBlur(mask, (15, 15), 0)
                return soft.astype(np.float32) / 255.0, True

    return generate_lung_mask(img_u8), False

def score_cam(model, extractor, img_pre_np, lung_mask, target_class=None):
    img_tf = tf.constant(img_pre_np, dtype=tf.float32)
    preds = model(img_tf, training=False).numpy()[0].astype(np.float32)

    if target_class is None:
        target_class = int(np.argmax(preds))

    feature_maps = extractor(img_tf, training=False).numpy()[0]
    H, W, C = feature_maps.shape
    norms = np.linalg.norm(feature_maps.reshape(-1, C), axis=0)
    top_idx = np.argsort(norms)[-TOP_K:]
    scores = np.zeros(TOP_K, dtype=np.float32)
    baseline = np.zeros_like(img_pre_np, dtype=np.float32)

    progress = st.progress(0, text="Running diagnostic analysis...")
    for i, ch in enumerate(top_idx):
        fmap = feature_maps[:, :, ch]
        fmin, fmax = fmap.min(), fmap.max()
        if fmax - fmin < 1e-8:
            continue

        fmap_n = ((fmap - fmin) / (fmax - fmin)).astype(np.float32)
        mask_ch = cv2.resize(fmap_n, (XRAY_IMG_SIZE[1], XRAY_IMG_SIZE[0]),
                             interpolation=cv2.INTER_LINEAR)[:, :, np.newaxis]
        masked = img_pre_np * mask_ch + baseline * (1 - mask_ch)
        out = model(tf.constant(masked, dtype=tf.float32), training=False).numpy()[0]
        scores[i] = float(out[target_class])

        progress.progress((i + 1) / TOP_K, text=f"Analyzing feature maps... {i+1}/{TOP_K}")
    progress.empty()

    cam = np.zeros((H, W), dtype=np.float32)
    for i, ch in enumerate(top_idx):
        fmap = feature_maps[:, :, ch]
        fmin, fmax = fmap.min(), fmap.max()
        if fmax - fmin < 1e-8:
            continue
        cam += scores[i] * ((fmap - fmin) / (fmax - fmin + 1e-8)).astype(np.float32)

    cam = np.maximum(cam, 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    cam_up = cv2.resize(cam, XRAY_IMG_SIZE, interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0, 1)
    cam_up *= lung_mask
    cam_up = cv2.GaussianBlur(cam_up, (15, 15), 0)

    if cam_up.max() > 1e-8:
        cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)

    return cam_up, target_class, float(preds[target_class]), preds

def make_overlay(img_u8, cam_up, pred_class, alpha=0.30, threshold=0.40):
    if pred_class == XRAY_NORMAL_IDX:
        return img_u8.copy(), []

    binary = (cam_up >= threshold).astype(np.uint8)
    colored = cv2.applyColorMap(np.uint8(255 * cam_up), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    overlay = img_u8.copy()
    roi = binary.astype(bool)
    overlay[roi] = cv2.addWeighted(img_u8, 1 - alpha, colored, alpha, 0)[roi]

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 80, 0), 2)

    return overlay, list(contours)

def create_xray_pdf_report(
    filename,
    pred_label,
    confidence,
    description,
    affected_area,
    layer_name,
    threshold,
    alpha,
    all_probs,
    img_u8,
    overlay
):
    pdf_buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=32,
        leftMargin=32,
        topMargin=30,
        bottomMargin=24
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='CenterTitleX',
        parent=styles['Title'],
        alignment=TA_CENTER,
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=14
    ))
    styles.add(ParagraphStyle(
        name='SubtleX',
        parent=styles['BodyText'],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        leading=14
    ))

    story = []

    story.append(Paragraph("Chest X-Ray Diagnostic Report", styles["CenterTitleX"]))
    story.append(Paragraph("AI-assisted classification and affected region visualization", styles["SubtleX"]))
    story.append(Spacer(1, 14))

    summary_data = [
        ["Scan File", filename],
        ["Patient", st.session_state.patient_info["name"]],
        ["Predicted Condition", pred_label],
        ["Confidence", f"{confidence:.1%}"],
        ["Affected Area", affected_area],
        ["Observation", description],
    ]

    summary_table = Table(summary_data, colWidths=[140, 360])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("<b>Class Probability Breakdown</b>", styles["Heading3"]))
    prob_data = [["Class", "Probability"]] + [[cls, f"{prob:.1%}"] for cls, prob in zip(XRAY_CLASSES, all_probs)]
    prob_table = Table(prob_data, colWidths=[220, 120])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("<b>Technical Details</b>", styles["Heading3"]))
    tech_data = [
        ["Model", "MobileNetV2 (Transfer Learning)"],
        ["Explainability", "Score-CAM"],
        ["Target Layer", layer_name],
        ["Image Size", f"{XRAY_IMG_SIZE[0]} × {XRAY_IMG_SIZE[1]} px"],
        ["Activation Threshold", str(threshold)],
        ["Overlay Alpha", str(alpha)],
    ]
    tech_table = Table(tech_data, colWidths=[160, 340])
    tech_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
    ]))
    story.append(tech_table)
    story.append(Spacer(1, 18))

    story.append(Paragraph("<b>Diagnostic Images</b>", styles["Heading3"]))

    original_bytes = np_to_png_bytes(img_u8)
    overlay_bytes = np_to_png_bytes(overlay)

    img1 = RLImage(original_bytes, width=220, height=220)
    img2 = RLImage(overlay_bytes, width=220, height=220)

    image_table = Table(
        [[img1, img2], ["Original X-Ray", "Affected Region Overlay"]],
        colWidths=[250, 250]
    )
    image_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(image_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Disclaimer: This report is generated for educational and demonstration purposes only. "
        "It is not a substitute for professional medical diagnosis.",
        styles["SubtleX"]
    ))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer

# ============================================================
# MRI FUNCTIONS
# ============================================================
def crop_mri_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if len(contours) == 0:
        return img

    c = max(contours, key=cv2.contourArea)

    extLeft = tuple(c[c[:, :, 0].argmin()])[0]
    extRight = tuple(c[c[:, :, 0].argmax()])[0]
    extTop = tuple(c[c[:, :, 1].argmin()])[0]
    extBottom = tuple(c[c[:, :, 1].argmax()])[0]

    new_img = img[extTop[1]:extBottom[1], extLeft[0]:extRight[0]]

    if new_img.size == 0:
        return img

    return new_img

def prepare_mri_image(pil_img):
    rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    cropped = crop_mri_image(bgr)
    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(cropped_rgb, MRI_IMG_SIZE)
    input_tensor = np.expand_dims(resized, axis=0)

    return rgb, cropped_rgb, resized, input_tensor

def predict_mri(model, pil_img):
    original, cropped, resized, tensor = prepare_mri_image(pil_img)
    preds = model.predict(tensor, verbose=0)
    idx = int(np.argmax(preds))
    label = MRI_CLASSES[idx]
    confidence = float(preds[0][idx])

    return {
        "original": original,
        "cropped": cropped,
        "resized": resized,
        "tensor": tensor,
        "preds": preds[0],
        "label": label,
        "confidence": confidence,
        "pred_idx": idx
    }

def viz_gradcam(model, image, interpolant=0.5):
    last_conv_layer = next(
        x for x in model.layers[::-1] if isinstance(x, K.layers.Conv2D)
    )

    target_layer = model.get_layer(last_conv_layer.name)
    original_img = image.copy()
    img = np.expand_dims(original_img, axis=0)

    prediction = model.predict(img, verbose=0)
    prediction_idx = np.argmax(prediction)

    with tf.GradientTape() as tape:
        gradient_model = Model([model.inputs], [target_layer.output, model.output])
        conv2d_out, prediction = gradient_model(img)
        loss = prediction[:, prediction_idx]

    gradients = tape.gradient(loss, conv2d_out)
    output = conv2d_out[0]
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))

    activation_map = np.zeros(output.shape[0:2], dtype=np.float32)

    for idx, weight in enumerate(weights):
        activation_map += weight * output[:, :, idx]

    activation_map = cv2.resize(
        activation_map.numpy(), (original_img.shape[1], original_img.shape[0])
    )

    activation_map = np.maximum(activation_map, 0)

    if activation_map.max() != activation_map.min():
        activation_map = (activation_map - activation_map.min()) / (
            activation_map.max() - activation_map.min()
        )

    activation_map = np.uint8(255 * activation_map)

    heatmap = cv2.applyColorMap(activation_map, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    original_img_uint8 = original_img.astype(np.uint8)
    overlay = np.uint8(original_img_uint8 * interpolant + heatmap * (1 - interpolant))

    return activation_map, heatmap, overlay, last_conv_layer.name

def estimate_affected_area(cam_gray, threshold=100):
    binary = (cam_gray >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_px = sum(cv2.contourArea(c) for c in contours)
    affected_pct = total_px / (MRI_IMG_SIZE[0] * MRI_IMG_SIZE[1]) * 100

    return affected_pct, contours

def create_mri_pdf_report(
    filename,
    pred_label,
    confidence,
    description,
    affected_area,
    layer_name,
    threshold,
    alpha,
    all_probs,
    original_img,
    cropped_img,
    heatmap_img,
    overlay_img
):
    pdf_buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=32,
        leftMargin=32,
        topMargin=30,
        bottomMargin=24
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='CenterTitleM',
        parent=styles['Title'],
        alignment=TA_CENTER,
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=14
    ))
    styles.add(ParagraphStyle(
        name='SubtleM',
        parent=styles['BodyText'],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        leading=14
    ))

    story = []

    story.append(Paragraph("Brain Tumor MRI Diagnostic Report", styles["CenterTitleM"]))
    story.append(Paragraph("AI-assisted classification and Grad-CAM region visualization", styles["SubtleM"]))
    story.append(Spacer(1, 14))

    summary_data = [
        ["Scan File", filename],
        ["Patient", st.session_state.patient_info["name"]],
        ["Predicted Condition", pred_label.upper()],
        ["Confidence", f"{confidence:.1%}"],
        ["Affected Area", affected_area],
        ["Observation", description],
    ]

    summary_table = Table(summary_data, colWidths=[140, 360])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("<b>Class Probability Breakdown</b>", styles["Heading3"]))
    prob_data = [["Class", "Probability"]] + [[cls.upper(), f"{prob:.1%}"] for cls, prob in zip(MRI_CLASSES, all_probs)]
    prob_table = Table(prob_data, colWidths=[220, 120])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("<b>Technical Details</b>", styles["Heading3"]))
    tech_data = [
        ["Model", "Brain Tumor Classification Model"],
        ["Explainability", "Grad-CAM"],
        ["Target Layer", layer_name],
        ["Image Size", f"{MRI_IMG_SIZE[0]} × {MRI_IMG_SIZE[1]} px"],
        ["Activation Threshold", str(threshold)],
        ["Overlay Alpha", str(alpha)],
    ]
    tech_table = Table(tech_data, colWidths=[160, 340])
    tech_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
    ]))
    story.append(tech_table)
    story.append(Spacer(1, 18))

    story.append(Paragraph("<b>Diagnostic Images</b>", styles["Heading3"]))

    original_bytes = np_to_png_bytes(cv2.resize(original_img, (300, 300)))
    cropped_bytes = np_to_png_bytes(cv2.resize(cropped_img, (300, 300)))
    heatmap_bytes = np_to_png_bytes(cv2.resize(heatmap_img, (300, 300)))
    overlay_bytes = np_to_png_bytes(cv2.resize(overlay_img, (300, 300)))

    img1 = RLImage(original_bytes, width=220, height=220)
    img2 = RLImage(cropped_bytes, width=220, height=220)
    img3 = RLImage(heatmap_bytes, width=220, height=220)
    img4 = RLImage(overlay_bytes, width=220, height=220)

    image_table = Table(
        [
            [img1, img2],
            [img3, img4],
            ["Original MRI", "Cropped MRI"],
            ["Activation Heatmap", "Affected Region Overlay"]
        ],
        colWidths=[250, 250]
    )
    image_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(image_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Disclaimer: This report is generated for educational and demonstration purposes only. "
        "It is not a substitute for professional medical diagnosis.",
        styles["SubtleM"]
    ))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer

# ============================================================
# DOCTOR DASHBOARD
# ============================================================
def doctor_dashboard():
    st.markdown("## 📊 Doctor Dashboard")

    doctor_id = st.session_state.doctor_info["doctor_id"]

    patients = load_json(PATIENTS_FILE, [])
    reports = load_json(REPORTS_FILE, [])

    my_patients = [p for p in patients if p["doctor_id"] == doctor_id]
    my_reports = [r for r in reports if r["doctor_id"] == doctor_id]

    total_patients = len(my_patients)
    total_reports = len(my_reports)
    xray_reports = len([r for r in my_reports if r["scan_type"] == "Chest X-ray"])
    mri_reports = len([r for r in my_reports if r["scan_type"] == "Brain MRI"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", total_patients)
    c2.metric("Total Reports", total_reports)
    c3.metric("Chest X-rays", xray_reports)
    c4.metric("Brain MRIs", mri_reports)

    st.divider()

    if not my_reports:
        st.info("No reports generated yet.")
        return

    df = pd.DataFrame(my_reports)

    st.markdown("### Report Analytics")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Prediction Distribution")
        pred_counts = df["prediction"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 3.2))
        pred_counts.plot(kind="bar", ax=ax)
        ax.set_title("Predictions by Class", fontsize=11)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_xlabel("Prediction", fontsize=10)
        ax.tick_params(axis='x', rotation=20)
        fig.tight_layout()
        st.pyplot(fig)

    with chart_col2:
        st.markdown("#### Scan Type Distribution")
        scan_counts = df["scan_type"].value_counts()

        fig2, ax2 = plt.subplots(figsize=(5, 3.2))
        scan_counts.plot(kind="pie", autopct="%1.1f%%", ax=ax2)
        ax2.set_ylabel("")
        ax2.set_title("Scan Type Share", fontsize=11)
        fig2.tight_layout()
        st.pyplot(fig2)

    st.markdown("### Recent Reports")
    df_display = df.sort_values("created_at", ascending=False)
    st.dataframe(df_display, use_container_width=True)

# ============================================================
# X-RAY TAB UI
# ============================================================
def run_xray_tab():
    st.markdown("### Chest X-Ray Diagnostic Dashboard")

    show_selected_patient_banner()

    if not st.session_state.patient_info_saved or not st.session_state.patient_info:
        st.stop()

    uploaded = st.file_uploader(
        "Upload chest X-ray (PNG or JPG)",
        type=["png", "jpg", "jpeg"],
        key="xray_uploader"
    )

    if uploaded is None:
        st.info("Upload a chest X-ray image to begin.")
        return

    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not read image. Please upload a valid PNG or JPG.")
        return

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_u8 = cv2.resize(img_rgb, XRAY_IMG_SIZE)
    img_pre = preprocess_input(img_u8.astype(np.float32))[np.newaxis]

    lung_mask, used_dataset_mask = get_lung_mask(uploaded.name, img_u8)

    xray_model = load_xray_model()
    extractor, layer_name = get_xray_extractor(xray_model)

    threshold = st.slider("Activation threshold", 0.2, 0.7, 0.4, 0.05, key="xray_threshold")
    alpha = st.slider("Overlay transparency", 0.1, 0.6, 0.3, 0.05, key="xray_alpha")
    show_mask = st.checkbox("Show lung mask", value=True, key="xray_show_mask")

    with st.spinner("Running AI analysis..."):
        cam_up, pred_cls, confidence, all_probs = score_cam(
            xray_model, extractor, img_pre, lung_mask
        )

    overlay, contours = make_overlay(img_u8, cam_up, pred_cls, alpha, threshold)
    pred_label = XRAY_CLASSES[pred_cls]

    affected_pct = 0.0
    if pred_cls != XRAY_NORMAL_IDX and contours:
        total_px = sum(cv2.contourArea(c) for c in contours)
        affected_pct = total_px / (XRAY_IMG_SIZE[0] * XRAY_IMG_SIZE[1]) * 100

    affected_area_text = "N/A (Normal)" if pred_label == "Normal" else f"~{affected_pct:.1f}%"

    result_color = XRAY_SEVERITY_COLOR[pred_label]
    icon = {"COVID-19": "🔴", "Lung Opacity": "🟠", "Normal": "🟢", "Viral Pneumonia": "🟣"}[pred_label]

    st.markdown(f"""
    <div class="result-box" style="border-left:6px solid {result_color};">
        <h2 style="margin:0; color:{result_color}; font-size:1.7rem;">{icon} {pred_label}</h2>
        <p style="margin:8px 0 0; color:#475569; font-size:1rem;">
            Confidence: <strong>{confidence:.1%}</strong><br>
            {XRAY_DESCRIPTIONS[pred_label]}
        </p>
    </div>
    """, unsafe_allow_html=True)

    top1, top2, top3 = st.columns(3)
    with top1:
        st.metric("Predicted Class", pred_label)
    with top2:
        st.metric("Confidence", f"{confidence:.1%}")
    with top3:
        st.metric("Affected Area", affected_area_text)

    if pred_label != "Normal":
        st.warning("AI screening result only. Clinical interpretation should be done by a qualified radiologist.")
    else:
        st.success("No major abnormality detected in this scan.")

    if used_dataset_mask:
        st.info("Using pre-computed lung mask from dataset for this image.")

    st.divider()
    st.markdown("### Visual Analysis")

    n_cols = 4 if show_mask else 3
    cols = st.columns(n_cols)
    col_idx = 0

    with cols[col_idx]:
        st.markdown("**Original X-Ray**")
        st.image(img_u8, width="stretch")
    col_idx += 1

    if show_mask:
        with cols[col_idx]:
            st.markdown("**Lung Mask**")
            mask_vis = (lung_mask * 255).astype(np.uint8)
            mask_rgb = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2RGB)
            st.image(mask_rgb, width="stretch")
        col_idx += 1

    with cols[col_idx]:
        st.markdown("**Activation Heatmap**")
        if pred_cls != XRAY_NORMAL_IDX:
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(cam_up, cmap="jet", vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f"Threshold: {threshold}", fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            st.image(buf.getvalue(), width="stretch")
        else:
            blank = np.zeros((*XRAY_IMG_SIZE, 3), dtype=np.uint8)
            st.image(blank, width="stretch")
            st.caption("No activation map shown for Normal prediction.")
    col_idx += 1

    with cols[col_idx]:
        st.markdown("**Affected Region Overlay**")
        st.image(overlay, width="stretch")
        if pred_cls != XRAY_NORMAL_IDX and contours:
            st.caption(f"Highlighted area: ~{affected_pct:.1f}% of image")

    st.divider()
    st.markdown("### Class Probability Breakdown")

    prob_cols = st.columns(4)
    for j, (cls, prob, color) in enumerate(zip(XRAY_CLASSES, all_probs, XRAY_CLASS_COLORS)):
        with prob_cols[j]:
            is_pred = (j == pred_cls)
            st.markdown(f"""
            <div style="border:{'2px solid '+color if is_pred else '1px solid #e2e8f0'};
                        border-radius:14px; padding:14px; text-align:center;
                        background:{color+'10' if is_pred else '#ffffff'};
                        box-shadow:0 4px 14px rgba(15,23,42,0.03);">
              <div style="font-size:1.5rem; font-weight:700; color:{color}">{prob:.1%}</div>
              <div style="font-size:0.92rem; color:#475569; margin-top:4px">{cls}</div>
              {'<div style="font-size:0.75rem;color:'+color+';font-weight:700;margin-top:4px">Predicted</div>' if is_pred else ''}
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(prob))

    st.divider()
    st.markdown("### Export Diagnostic Report")

    pdf_file = create_xray_pdf_report(
        filename=uploaded.name,
        pred_label=pred_label,
        confidence=confidence,
        description=XRAY_DESCRIPTIONS[pred_label],
        affected_area=affected_area_text,
        layer_name=layer_name,
        threshold=threshold,
        alpha=alpha,
        all_probs=all_probs,
        img_u8=img_u8,
        overlay=overlay
    )

    pdf_bytes = pdf_file.getvalue()
    pdf_name = f"xray_report_{Path(uploaded.name).stem}.pdf"

    st.download_button(
        label="📄 Export Full Report as PDF",
        data=pdf_bytes,
        file_name=pdf_name,
        mime="application/pdf"
    )

    if st.button("📧 Send Report to Patient Email", key="send_xray_email"):
        try:
            send_email_with_report(
                to_email=st.session_state.patient_info["email"],
                subject="Your Chest X-Ray Diagnostic Report",
                body=f"""
Hello {st.session_state.patient_info['name']},

Please find attached your Chest X-Ray diagnostic report.

This report is AI-generated and intended for assistive and educational purposes only. Please consult your doctor for clinical interpretation.

Regards,
{st.session_state.doctor_info['name']}
""",
                pdf_bytes=pdf_bytes,
                pdf_filename=pdf_name
            )
            save_report_record("Chest X-ray", pred_label, confidence, uploaded.name)
            st.success(f"Report sent successfully to {st.session_state.patient_info['email']}")
        except Exception as e:
            st.error(f"Failed to send email: {e}")

    st.divider()
    with st.expander("Technical Details"):
        st.markdown(f"""
        | Parameter | Value |
        |---|---|
        | Model | MobileNetV2 (transfer learning) |
        | Explainability | Score-CAM |
        | Target layer | `{layer_name}` |
        | Lung mask | Generated from image / dataset mask |
        | Image size | {XRAY_IMG_SIZE[0]}×{XRAY_IMG_SIZE[1]} px |
        | Activation threshold | {threshold} |
        | Overlay alpha | {alpha} |
        | Predicted class | **{pred_label}** |
        | Confidence | **{confidence:.4f}** |
        | Affected lung area | {affected_area_text} |
        """)

# ============================================================
# MRI TAB UI
# ============================================================
def run_mri_tab():
    st.markdown("### Brain Tumor MRI Diagnostic Dashboard")

    show_selected_patient_banner()

    if not st.session_state.patient_info_saved or not st.session_state.patient_info:
        st.stop()

    uploaded = st.file_uploader(
        "Upload brain MRI (PNG or JPG)",
        type=["png", "jpg", "jpeg"],
        key="mri_uploader"
    )

    if uploaded is None:
        st.info("Upload a brain MRI image to begin.")
        return

    threshold = st.slider("Activation threshold", 50, 200, 100, 5, key="mri_threshold")
    alpha = st.slider("Overlay transparency", 0.1, 0.9, 0.5, 0.05, key="mri_alpha")

    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not read image. Please upload a valid PNG or JPG.")
        return

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    mri_model = load_mri_model()

    with st.spinner("Running AI analysis..."):
        result = predict_mri(mri_model, pil_img)
        cam_gray, heatmap, overlay, layer_name = viz_gradcam(mri_model, result["resized"], interpolant=alpha)
        affected_pct, contours = estimate_affected_area(cam_gray, threshold=threshold)

    pred_label = result["label"]
    confidence = result["confidence"]
    affected_area_text = "N/A (No Tumor)" if pred_label == "notumor" else f"~{affected_pct:.1f}%"

    result_color = MRI_SEVERITY_COLOR[pred_label]
    icon = {
        "glioma": "🔴",
        "meningioma": "🟠",
        "notumor": "🟢",
        "pituitary": "🟣"
    }[pred_label]

    st.markdown(f"""
    <div class="result-box" style="border-left:6px solid {result_color};">
        <h2 style="margin:0; color:{result_color}; font-size:1.7rem;">{icon} {pred_label.upper()}</h2>
        <p style="margin:8px 0 0; color:#475569; font-size:1rem;">
            Confidence: <strong>{confidence:.1%}</strong><br>
            {MRI_DESCRIPTIONS[pred_label]}
        </p>
    </div>
    """, unsafe_allow_html=True)

    top1, top2, top3 = st.columns(3)
    with top1:
        st.metric("Predicted Class", pred_label.upper())
    with top2:
        st.metric("Confidence", f"{confidence:.1%}")
    with top3:
        st.metric("Affected Area", affected_area_text)

    if pred_label != "notumor":
        st.warning("AI screening result only. Clinical interpretation should be done by a qualified radiologist.")
    else:
        st.success("No major abnormality detected in this MRI.")

    st.divider()
    st.markdown("### Visual Analysis")

    cols = st.columns(4)

    with cols[0]:
        st.markdown("**Original MRI**")
        st.image(result["original"], width="stretch")

    with cols[1]:
        st.markdown("**Cropped MRI**")
        st.image(result["cropped"], width="stretch")

    with cols[2]:
        st.markdown("**Activation Heatmap**")
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(cam_gray, cmap="jet")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"Threshold: {threshold}", fontsize=10)
        ax.axis("off")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        st.image(buf.getvalue(), width="stretch")

    with cols[3]:
        st.markdown("**Affected Region Overlay**")
        st.image(overlay, width="stretch")
        if pred_label != "notumor":
            st.caption(f"Highlighted area: ~{affected_pct:.1f}% of image")

    st.divider()
    st.markdown("### Class Probability Breakdown")

    prob_cols = st.columns(4)
    for j, (cls, prob, color) in enumerate(zip(MRI_CLASSES, result["preds"], MRI_CLASS_COLORS)):
        with prob_cols[j]:
            is_pred = (j == result["pred_idx"])
            st.markdown(f"""
            <div style="border:{'2px solid '+color if is_pred else '1px solid #e2e8f0'};
                        border-radius:14px; padding:14px; text-align:center;
                        background:{color+'10' if is_pred else '#ffffff'};
                        box-shadow:0 4px 14px rgba(15,23,42,0.03);">
              <div style="font-size:1.5rem; font-weight:700; color:{color}">{prob:.1%}</div>
              <div style="font-size:0.92rem; color:#475569; margin-top:4px">{cls.upper()}</div>
              {'<div style="font-size:0.75rem;color:'+color+';font-weight:700;margin-top:4px">Predicted</div>' if is_pred else ''}
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(prob))

    st.divider()
    st.markdown("### Export Diagnostic Report")

    pdf_file = create_mri_pdf_report(
        filename=uploaded.name,
        pred_label=pred_label,
        confidence=confidence,
        description=MRI_DESCRIPTIONS[pred_label],
        affected_area=affected_area_text,
        layer_name=layer_name,
        threshold=threshold,
        alpha=alpha,
        all_probs=result["preds"],
        original_img=result["original"],
        cropped_img=result["cropped"],
        heatmap_img=heatmap,
        overlay_img=overlay
    )

    pdf_bytes = pdf_file.getvalue()
    pdf_name = f"brain_mri_report_{Path(uploaded.name).stem}.pdf"

    st.download_button(
        label="📄 Export Full Report as PDF",
        data=pdf_bytes,
        file_name=pdf_name,
        mime="application/pdf"
    )

    if st.button("📧 Send Report to Patient Email", key="send_mri_email"):
        try:
            send_email_with_report(
                to_email=st.session_state.patient_info["email"],
                subject="Your Brain MRI Diagnostic Report",
                body=f"""
Hello {st.session_state.patient_info['name']},

Please find attached your Brain MRI diagnostic report.

This report is AI-generated and intended for assistive and educational purposes only. Please consult your doctor for clinical interpretation.

Regards,
{st.session_state.doctor_info['name']}
""",
                pdf_bytes=pdf_bytes,
                pdf_filename=pdf_name
            )
            save_report_record("Brain MRI", pred_label, confidence, uploaded.name)
            st.success(f"Report sent successfully to {st.session_state.patient_info['email']}")
        except Exception as e:
            st.error(f"Failed to send email: {e}")

    st.divider()
    with st.expander("Technical Details"):
        st.markdown(f"""
        | Parameter | Value |
        |---|---|
        | Model | Brain Tumor Classification Model |
        | Explainability | Grad-CAM |
        | Target layer | `{layer_name}` |
        | Image size | {MRI_IMG_SIZE[0]}×{MRI_IMG_SIZE[1]} px |
        | Activation threshold | {threshold} |
        | Overlay alpha | {alpha} |
        | Predicted class | **{pred_label.upper()}** |
        | Confidence | **{confidence:.4f}** |
        | Highlighted region | {affected_area_text} |
        """)

# ============================================================
# MAIN APP
# ============================================================
if not st.session_state.doctor_logged_in:
    login_screen()
    st.stop()

with st.sidebar:
    st.markdown("""
    <div style="
        padding: 18px 16px;
        border-radius: 18px;
        border: 1px solid rgba(128,128,128,0.22);
        background: rgba(127,127,127,0.06);
        margin-bottom: 18px;
    ">
        <div style="
            font-size: 1.4rem;
            font-weight: 700;
            margin-bottom: 4px;
        ">
            Health<span style="color:#2563eb;">+</span>Care
        </div>
        <div style="
            font-size: 0.9rem;
            opacity: 0.8;
            line-height: 1.6;
        ">
            AI-assisted medical imaging workspace for doctors.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        padding: 16px 14px;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,0.22);
        background: rgba(127,127,127,0.05);
        margin-bottom: 16px;
    ">
        <div style="font-size: 0.82rem; opacity: 0.7; margin-bottom: 6px;">
            Logged in as
        </div>
        <div style="font-size: 1rem; font-weight: 600; margin-bottom: 4px;">
            """ + st.session_state.doctor_info['name'] + """
        </div>
        <div style="font-size: 0.85rem; opacity: 0.75;">
            Doctor ID: """ + st.session_state.doctor_info['doctor_id'] + """
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.doctor_logged_in = False
        st.session_state.doctor_info = None
        st.session_state.patient_info_saved = False
        st.session_state.patient_info = None
        st.session_state.selected_patient_id = None
        st.rerun()

    st.markdown("<div style='margin-top:18px;'></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style="
        padding: 16px 14px;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,0.22);
        background: rgba(127,127,127,0.05);
        margin-bottom: 16px;
    ">
        <div style="font-size: 1rem; font-weight: 600; margin-bottom: 10px;">
            Workflow
        </div>
        <div style="font-size: 0.92rem; line-height: 1.9;">
            1. Manage / select patient<br>
            2. Open scan tab<br>
            3. Upload image<br>
            4. Analyze report<br>
            5. Export / email report
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.patient_info_saved and st.session_state.patient_info:
        p = st.session_state.patient_info
        st.markdown(f"""
        <div style="
            padding: 16px 14px;
            border-radius: 16px;
            border: 1px solid rgba(128,128,128,0.22);
            background: rgba(127,127,127,0.05);
            margin-bottom: 10px;
        ">
            <div style="font-size: 1rem; font-weight: 600; margin-bottom: 8px;">
                Current Patient
            </div>
            <div style="font-size: 0.9rem; line-height: 1.75;">
                <strong>{p['name']}</strong><br>
                Age: {p['age']}<br>
                Phone: {p['phone']}<br>
                Email: {p['email']}
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<style>
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
    padding-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="margin-bottom: 1rem;">
    <h1 style="
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        line-height: 1.2;
    ">
        AI Medical Imaging Suite
    </h1>
    <p style="
        margin-top: 8px;
        font-size: 1rem;
        opacity: 0.8;
    ">
        Restricted doctor portal for AI-based Chest X-ray and Brain MRI analysis.
    </p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "👤 Patient Management",
    "🫁 Chest X-ray",
    "🧠 Brain MRI",
    "📊 Doctor Dashboard"
])

with tab1:
    patient_management()

with tab2:
    run_xray_tab()

with tab3:
    run_mri_tab()

with tab4:
    doctor_dashboard()