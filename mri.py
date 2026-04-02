import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import tensorflow.keras as K
import matplotlib.pyplot as plt
import io
from pathlib import Path
from PIL import Image
from tensorflow.keras.models import Model

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor MRI Diagnostic Report",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1300px;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #475569;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .card {
        background: #ffffff;
        padding: 18px 20px;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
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

    .stButton>button, .stDownloadButton>button {
        border-radius: 12px;
        padding: 0.6rem 1rem;
        border: 1px solid #cbd5e1;
        font-weight: 600;
        background: #0f172a;
        color: white;
    }

    .stButton>button:hover, .stDownloadButton>button:hover {
        background: #1e293b;
        border-color: #1e293b;
    }

    .result-box {
        padding: 18px 20px;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        background: #ffffff;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
    }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
MODEL_PATH = "model/model.keras"
IMG_SIZE = (240, 240)

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_COLORS = ["#E53935", "#FB8C00", "#43A047", "#8E24AA"]
NORMAL_IDX = 2

DESCRIPTIONS = {
    "glioma": "MRI features are most consistent with Glioma.",
    "meningioma": "MRI features are most consistent with Meningioma.",
    "notumor": "No tumor-like pattern detected in the uploaded MRI.",
    "pituitary": "MRI features are most consistent with Pituitary tumor."
}

SEVERITY_COLOR = {
    "glioma": "#E53935",
    "meningioma": "#FB8C00",
    "notumor": "#43A047",
    "pituitary": "#8E24AA",
}

# ── Load model ────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model...")
def load_model():
    tf.keras.mixed_precision.set_global_policy("float32")
    return tf.keras.models.load_model(MODEL_PATH)

# ── MRI Crop Logic (same notebook style) ─────────────────────
def crop_image(img):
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

# ── Prepare image ─────────────────────────────────────────────
def prepare_image(pil_img):
    rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    cropped = crop_image(bgr)
    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(cropped_rgb, IMG_SIZE)

    # IMPORTANT: exact notebook style (NO normalization)
    input_tensor = np.expand_dims(resized, axis=0)

    return rgb, cropped_rgb, resized, input_tensor

# ── Prediction ────────────────────────────────────────────────
def predict_mri(model, pil_img):
    original, cropped, resized, tensor = prepare_image(pil_img)

    preds = model.predict(tensor, verbose=0)
    idx = int(np.argmax(preds))
    label = CLASSES[idx]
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

# ── Grad-CAM (same notebook style) ───────────────────────────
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

# ── Tumor area estimation ─────────────────────────────────────
def estimate_affected_area(cam_gray, threshold=100):
    binary = (cam_gray >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_px = sum(cv2.contourArea(c) for c in contours)
    affected_pct = total_px / (IMG_SIZE[0] * IMG_SIZE[1]) * 100

    return affected_pct, contours

# ── PDF HELPERS ───────────────────────────────────────────────
def np_to_png_bytes(img_np):
    pil_img = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf

def create_pdf_report(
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
        name='CenterTitle',
        parent=styles['Title'],
        alignment=TA_CENTER,
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=14
    ))
    styles.add(ParagraphStyle(
        name='Subtle',
        parent=styles['BodyText'],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        leading=14
    ))

    story = []

    story.append(Paragraph("Brain Tumor MRI Diagnostic Report", styles["CenterTitle"]))
    story.append(Paragraph("AI-assisted classification and Grad-CAM region visualization", styles["Subtle"]))
    story.append(Spacer(1, 14))

    summary_data = [
        ["Scan File", filename],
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
    prob_data = [["Class", "Probability"]] + [[cls.upper(), f"{prob:.1%}"] for cls, prob in zip(CLASSES, all_probs)]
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
        ["Model", "CNN / Transfer Learning Model"],
        ["Explainability", "Grad-CAM"],
        ["Target Layer", layer_name],
        ["Image Size", f"{IMG_SIZE[0]} × {IMG_SIZE[1]} px"],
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
        styles["Subtle"]
    ))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### About")
    st.markdown("""
    This tool uses a **Brain MRI classification model** + **Grad-CAM** to classify MRI scans and visually highlight suspicious regions.

    **Supported classes**
    - 🔴 Glioma
    - 🟠 Meningioma
    - 🟢 No Tumor
    - 🟣 Pituitary
    """)

    st.divider()

    st.markdown("### Analysis Settings")
    threshold = st.slider("Activation threshold", 50, 200, 100, 5,
                          help="Higher values show fewer, stronger highlighted regions")
    alpha     = st.slider("Overlay transparency", 0.1, 0.9, 0.5, 0.05,
                          help="Controls heatmap blending over the MRI")

    st.divider()
    st.caption("For educational and demonstration use only.")

# ── Main UI ───────────────────────────────────────────────────
st.markdown('<div class="main-title">Brain Tumor MRI Diagnostic Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload a brain MRI image to generate AI-based classification, visual region analysis, and a downloadable PDF report.</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload brain MRI (PNG or JPG)",
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)

if uploaded is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="card"><div class="section-title">1. Upload Scan</div><div class="small-muted">Select a brain MRI image in PNG or JPG format.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="section-title">2. Run Analysis</div><div class="small-muted">The model predicts the tumor class and highlights suspicious regions.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card"><div class="section-title">3. Export Report</div><div class="small-muted">Download a clean PDF summary of the full result.</div></div>', unsafe_allow_html=True)
    st.stop()

# ── Decode image ──────────────────────────────────────────────
file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
if img_bgr is None:
    st.error("Could not read image. Please upload a valid PNG or JPG.")
    st.stop()

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
pil_img = Image.fromarray(img_rgb)

model = load_model()

with st.spinner("Running AI analysis..."):
    result = predict_mri(model, pil_img)
    cam_gray, heatmap, overlay, layer_name = viz_gradcam(model, result["resized"], interpolant=alpha)
    affected_pct, contours = estimate_affected_area(cam_gray, threshold=threshold)

pred_label = result["label"]
confidence = result["confidence"]
affected_area_text = "N/A (No Tumor)" if pred_label == "notumor" else f"~{affected_pct:.1f}%"

# ── Result banner ─────────────────────────────────────────────
result_color = SEVERITY_COLOR[pred_label]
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
        {DESCRIPTIONS[pred_label]}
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

# ── Visual Analysis ───────────────────────────────────────────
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

# ── Probability breakdown ─────────────────────────────────────
st.markdown("### Class Probability Breakdown")
prob_cols = st.columns(4)
for j, (cls, prob, color) in enumerate(zip(CLASSES, result["preds"], CLASS_COLORS)):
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

# ── PDF Export ────────────────────────────────────────────────
st.markdown("### Export Diagnostic Report")

pdf_file = create_pdf_report(
    filename=uploaded.name,
    pred_label=pred_label,
    confidence=confidence,
    description=DESCRIPTIONS[pred_label],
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

st.download_button(
    label="📄 Export Full Report as PDF",
    data=pdf_file,
    file_name=f"brain_mri_report_{Path(uploaded.name).stem}.pdf",
    mime="application/pdf",
    use_container_width=False
)

st.divider()

# ── Technical details ─────────────────────────────────────────
with st.expander("Technical Details"):
    st.markdown(f"""
    | Parameter | Value |
    |---|---|
    | Model | Brain Tumor Classification Model |
    | Explainability | Grad-CAM |
    | Target layer | `{layer_name}` |
    | Image size | {IMG_SIZE[0]}×{IMG_SIZE[1]} px |
    | Activation threshold | {threshold} |
    | Overlay alpha | {alpha} |
    | Predicted class | **{pred_label.upper()}** |
    | Confidence | **{confidence:.4f}** |
    | Highlighted region | {affected_area_text} |
    """)