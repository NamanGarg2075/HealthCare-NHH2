import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt
import io
from pathlib import Path
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Chest X-Ray Diagnostic Report",
    page_icon="🫁",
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

MODEL_PATH   = "xray_classifier.keras"
IMG_SIZE     = (224, 224)
CLASSES      = ["COVID-19", "Lung Opacity", "Normal", "Viral Pneumonia"]
CLASS_COLORS = ["#E53935", "#FB8C00", "#43A047", "#8E24AA"]
NORMAL_IDX   = 2
TOP_K        = 30

DESCRIPTIONS = {
    "COVID-19":        "Ground-glass opacities and bilateral infiltrates consistent with COVID-19 pneumonia.",
    "Lung Opacity":    "Non-specific haziness detected in lung fields — may indicate infection, fluid, or other pathology.",
    "Normal":          "No significant abnormalities detected. Lung fields appear clear.",
    "Viral Pneumonia": "Interstitial infiltrates and consolidation patterns consistent with viral pneumonia.",
}
SEVERITY_COLOR = {
    "COVID-19":        "#E53935",
    "Lung Opacity":    "#FB8C00",
    "Normal":          "#43A047",
    "Viral Pneumonia": "#8E24AA",
}

# ── Load model ────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model...")
def load_model():
    tf.keras.mixed_precision.set_global_policy("float32")
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource(show_spinner=False)
def get_extractor(_model):
    mobilenet = None
    for layer in _model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            mobilenet = layer
            break
    for name in ["block_13_expand_relu", "out_relu", "Conv_1"]:
        try:
            target = mobilenet.get_layer(name)
            return tf.keras.Model(inputs=mobilenet.input,
                                  outputs=target.output,
                                  name="extractor"), name
        except ValueError:
            continue


# ── Lung mask: dataset lookup first, OpenCV fallback ─────────
DATA_DIR = "./COVID-19_Radiography_Dataset"

def get_lung_mask(filename, img_u8):
    fname = Path(filename).stem

    prefix_map = {
        "COVID":           "COVID",
        "Lung_Opacity":    "Lung_Opacity",
        "Normal":          "Normal",
        "Viral Pneumonia": "Viral Pneumonia",
    }
    class_folder = None
    for prefix, folder in prefix_map.items():
        if fname.startswith(prefix):
            class_folder = folder
            break

    if class_folder:
        for ext in [".png", ".jpg"]:
            mask_path = Path(DATA_DIR) / class_folder / "masks" / (fname + ext)
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, IMG_SIZE)
                _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
                soft = cv2.GaussianBlur(mask, (15, 15), 0)
                return soft.astype(np.float32) / 255.0, True

    return generate_lung_mask(img_u8), False


def generate_lung_mask(img_u8):
    gray    = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    h, w    = gray.shape
    clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    eq      = clahe.apply(gray)
    blurred = cv2.GaussianBlur(eq, (7, 7), 0)
    adaptive = cv2.adaptiveThreshold(blurred, 255,
                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                   cv2.THRESH_BINARY_INV, blockSize=51, C=5)
    border = np.zeros_like(adaptive)
    mx, my = int(w*0.08), int(h*0.08)
    border[my:h-my, mx:w-mx] = 255
    adaptive = cv2.bitwise_and(adaptive, border)
    k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    cl = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, k, iterations=3)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
    op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, k2, iterations=2)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(op, 8)
    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bh   = stats[i, cv2.CC_STAT_HEIGHT]
        bw_  = stats[i, cv2.CC_STAT_WIDTH]
        cx, cy = centroids[i]
        if area < h*w*0.02 or area > h*w*0.55: continue
        if bh / (bw_ + 1e-6) < 0.5: continue
        if cx < w*0.05 or cx > w*0.95 or cy > h*0.88: continue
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


# ── Score-CAM ─────────────────────────────────────────────────
def score_cam(model, extractor, img_pre_np, lung_mask, target_class=None):
    img_tf  = tf.constant(img_pre_np, dtype=tf.float32)
    preds   = model(img_tf, training=False).numpy()[0].astype(np.float32)
    if target_class is None:
        target_class = int(np.argmax(preds))

    feature_maps = extractor(img_tf, training=False).numpy()[0]
    H, W, C = feature_maps.shape
    norms   = np.linalg.norm(feature_maps.reshape(-1, C), axis=0)
    top_idx = np.argsort(norms)[-TOP_K:]
    scores  = np.zeros(TOP_K, dtype=np.float32)
    baseline = np.zeros_like(img_pre_np, dtype=np.float32)

    progress = st.progress(0, text="Running diagnostic analysis...")
    for i, ch in enumerate(top_idx):
        fmap = feature_maps[:, :, ch]
        fmin, fmax = fmap.min(), fmap.max()
        if fmax - fmin < 1e-8:
            continue
        fmap_n = ((fmap - fmin) / (fmax - fmin)).astype(np.float32)
        mask_ch = cv2.resize(fmap_n, (IMG_SIZE[1], IMG_SIZE[0]),
                             interpolation=cv2.INTER_LINEAR)[:, :, np.newaxis]
        masked = img_pre_np * mask_ch + baseline * (1 - mask_ch)
        out    = model(tf.constant(masked, dtype=tf.float32), training=False).numpy()[0]
        scores[i] = float(out[target_class])
        progress.progress((i + 1) / TOP_K,
                          text=f"Analyzing feature maps... {i+1}/{TOP_K}")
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

    cam_up = cv2.resize(cam, IMG_SIZE, interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0, 1)
    cam_up *= lung_mask
    cam_up  = cv2.GaussianBlur(cam_up, (15, 15), 0)
    if cam_up.max() > 1e-8:
        cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)

    return cam_up, target_class, float(preds[target_class]), preds


def make_overlay(img_u8, cam_up, pred_class, alpha=0.30, threshold=0.40):
    if pred_class == NORMAL_IDX:
        return img_u8.copy(), []

    binary  = (cam_up >= threshold).astype(np.uint8)
    colored = cv2.applyColorMap(np.uint8(255 * cam_up), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = img_u8.copy()
    roi     = binary.astype(bool)
    overlay[roi] = cv2.addWeighted(img_u8, 1 - alpha, colored, alpha, 0)[roi]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 80, 0), 2)
    return overlay, list(contours)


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

    story.append(Paragraph("Chest X-Ray Diagnostic Report", styles["CenterTitle"]))
    story.append(Paragraph("AI-assisted classification and affected region visualization", styles["Subtle"]))
    story.append(Spacer(1, 14))

    summary_data = [
        ["Scan File", filename],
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
    prob_data = [["Class", "Probability"]] + [[cls, f"{prob:.1%}"] for cls, prob in zip(CLASSES, all_probs)]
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
        styles["Subtle"]
    ))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### About")
    st.markdown("""
    This tool uses **MobileNetV2** + **Score-CAM** to classify chest X-rays and visually highlight suspicious lung regions.

    **Supported classes**
    - 🔴 COVID-19
    - 🟠 Lung Opacity
    - 🟢 Normal
    - 🟣 Viral Pneumonia
    """)

    st.divider()

    st.markdown("### Analysis Settings")
    threshold = st.slider("Activation threshold", 0.2, 0.7, 0.4, 0.05,
                          help="Higher values show fewer, stronger highlighted regions")
    alpha     = st.slider("Overlay transparency", 0.1, 0.6, 0.3, 0.05,
                          help="Controls heatmap blending over the X-ray")
    show_mask = st.checkbox("Show lung mask", value=True,
                            help="Preview detected lung segmentation region")

    st.divider()
    st.caption("For educational and demonstration use only.")

# ── Main UI ───────────────────────────────────────────────────
st.markdown('<div class="main-title">Chest X-Ray Diagnostic Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload a chest X-ray image to generate AI-based classification, visual region analysis, and a downloadable PDF report.</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload chest X-ray (PNG or JPG)",
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)

if uploaded is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="card"><div class="section-title">1. Upload Scan</div><div class="small-muted">Select a chest X-ray image in PNG or JPG format.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="section-title">2. Run Analysis</div><div class="small-muted">The model predicts the class and detects suspicious regions.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card"><div class="section-title">3. Export Report</div><div class="small-muted">Download a clean PDF summary of the full result.</div></div>', unsafe_allow_html=True)
    st.stop()

# ── Decode image ──────────────────────────────────────────────
file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
if img_bgr is None:
    st.error("Could not read image. Please upload a valid PNG or JPG.")
    st.stop()

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_u8  = cv2.resize(img_rgb, IMG_SIZE)
img_pre = preprocess_input(img_u8.astype(np.float32))[np.newaxis]

lung_mask, used_dataset_mask = get_lung_mask(uploaded.name, img_u8)

model = load_model()
extractor, layer_name = get_extractor(model)

with st.spinner("Running AI analysis..."):
    cam_up, pred_cls, confidence, all_probs = score_cam(
        model, extractor, img_pre, lung_mask
    )

overlay, contours = make_overlay(img_u8, cam_up, pred_cls, alpha, threshold)
pred_label = CLASSES[pred_cls]

affected_pct = 0.0
if pred_cls != NORMAL_IDX and contours:
    total_px = sum(cv2.contourArea(c) for c in contours)
    affected_pct = total_px / (IMG_SIZE[0] * IMG_SIZE[1]) * 100

affected_area_text = "N/A (Normal)" if pred_label == "Normal" else f"~{affected_pct:.1f}%"

# ── Result banner ─────────────────────────────────────────────
result_color = SEVERITY_COLOR[pred_label]
icon = {"COVID-19": "🔴", "Lung Opacity": "🟠",
        "Normal": "🟢", "Viral Pneumonia": "🟣"}[pred_label]

st.markdown(f"""
<div class="result-box" style="border-left:6px solid {result_color};">
    <h2 style="margin:0; color:{result_color}; font-size:1.7rem;">{icon} {pred_label}</h2>
    <p style="margin:8px 0 0; color:#475569; font-size:1rem;">
        Confidence: <strong>{confidence:.1%}</strong><br>
        {DESCRIPTIONS[pred_label]}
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

# ── Image columns ─────────────────────────────────────────────
st.markdown("### Visual Analysis")

n_cols  = 4 if show_mask else 3
cols    = st.columns(n_cols)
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
    if pred_cls != NORMAL_IDX:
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
        blank = np.zeros((*IMG_SIZE, 3), dtype=np.uint8)
        st.image(blank, width="stretch")
        st.caption("No activation map shown for Normal prediction.")
col_idx += 1

with cols[col_idx]:
    st.markdown("**Affected Region Overlay**")
    st.image(overlay, width="stretch")
    if pred_cls != NORMAL_IDX and contours:
        st.caption(f"Highlighted area: ~{affected_pct:.1f}% of image")

st.divider()

# ── Probability breakdown ─────────────────────────────────────
st.markdown("### Class Probability Breakdown")
prob_cols = st.columns(4)
for j, (cls, prob, color) in enumerate(zip(CLASSES, all_probs, CLASS_COLORS)):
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
    all_probs=all_probs,
    img_u8=img_u8,
    overlay=overlay
)

st.download_button(
    label="📄 Export Full Report as PDF",
    data=pdf_file,
    file_name=f"xray_report_{Path(uploaded.name).stem}.pdf",
    mime="application/pdf",
    use_container_width=False
)

st.divider()

# ── Technical details ─────────────────────────────────────────
with st.expander("Technical Details"):
    st.markdown(f"""
    | Parameter | Value |
    |---|---|
    | Model | MobileNetV2 (transfer learning) |
    | Explainability | Score-CAM |
    | Target layer | `{layer_name}` |
    | Lung mask | Generated from image / dataset mask |
    | Image size | {IMG_SIZE[0]}×{IMG_SIZE[1]} px |
    | Activation threshold | {threshold} |
    | Overlay alpha | {alpha} |
    | Predicted class | **{pred_label}** |
    | Confidence | **{confidence:.4f}** |
    | Affected lung area | {affected_area_text} |
    """)