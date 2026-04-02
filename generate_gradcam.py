import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from pathlib import Path

tf.keras.mixed_precision.set_global_policy("float32")

MODEL_PATH = "xray_classifier.keras"
DATA_DIR   = "./COVID-19_Radiography_Dataset"
IMG_SIZE   = (224, 224)
CLASSES    = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
CLASS_COLORS = ["#E53935", "#FB8C00", "#43A047", "#8E24AA"]
OUT_PATH   = "gradcam_results.png"
N_SAMPLES  = 8   # 2 per class
TOP_K      = 30
NORMAL_CLASS_IDX = 2

print("Loading model …")
model = tf.keras.models.load_model(MODEL_PATH)

mobilenet = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
        mobilenet = layer
        break
assert mobilenet is not None

for name in ["block_13_expand_relu", "out_relu", "Conv_1"]:
    try:
        target_layer = mobilenet.get_layer(name)
        print(f"GradCAM layer: {name}")
        break
    except ValueError:
        continue

spatial_extractor = tf.keras.Model(
    inputs=mobilenet.input, outputs=target_layer.output, name="extractor")


# ── Lung mask loader ─────────────────────────────────────────
def load_lung_mask(image_path):
    """Load corresponding lung mask if available, else return all-ones mask."""
    p = Path(image_path)
    # Dataset structure: ClassName/images/img.png → ClassName/masks/img.png
    mask_path = p.parent.parent / "masks" / p.name
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, IMG_SIZE)
        _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
        return mask.astype(np.float32) / 255.0
    return np.ones(IMG_SIZE, dtype=np.float32)


# ── Score-CAM ────────────────────────────────────────────────
def score_cam(img_pre_np, target_class=None):
    img_tf  = tf.constant(img_pre_np, dtype=tf.float32)
    preds   = model(img_tf, training=False).numpy()[0].astype(np.float32)

    if target_class is None:
        target_class = int(np.argmax(preds))
    confidence = float(preds[target_class])

    feature_maps = spatial_extractor(img_tf, training=False).numpy()[0]  # H,W,C
    H, W, C = feature_maps.shape

    norms   = np.linalg.norm(feature_maps.reshape(-1, C), axis=0)
    top_idx = np.argsort(norms)[-TOP_K:]

    scores   = np.zeros(TOP_K, dtype=np.float32)
    baseline = np.zeros_like(img_pre_np, dtype=np.float32)

    for i, ch in enumerate(top_idx):
        fmap = feature_maps[:, :, ch]
        fmin, fmax = fmap.min(), fmap.max()
        if fmax - fmin < 1e-8:
            continue
        fmap_n = ((fmap - fmin) / (fmax - fmin)).astype(np.float32)
        mask   = cv2.resize(fmap_n, (IMG_SIZE[1], IMG_SIZE[0]),
                            interpolation=cv2.INTER_LINEAR)[:, :, np.newaxis]
        masked = img_pre_np * mask + baseline * (1 - mask)
        out    = model(tf.constant(masked, dtype=tf.float32), training=False).numpy()[0]
        scores[i] = float(out[target_class])

    cam = np.zeros((H, W), dtype=np.float32)
    for i, ch in enumerate(top_idx):
        fmap = feature_maps[:, :, ch]
        fmin, fmax = fmap.min(), fmap.max()
        if fmax - fmin < 1e-8:
            continue
        cam += scores[i] * (fmap - fmin) / (fmax - fmin + 1e-8)

    cam = np.maximum(cam, 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, target_class, confidence, preds


def make_overlay(img_u8, cam, lung_mask, pred_class, alpha=0.30, threshold=0.40):
    """
    Clinical-quality overlay:
      - Confine to lung mask
      - Gaussian smooth for anatomical coherence
      - Threshold: only show activations above 0.4
      - Lower alpha so radiograph detail is preserved
      - For Normal predictions: no overlay (green border only)
    """
    h, w = img_u8.shape[:2]
    cam_up   = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_up   = np.clip(cam_up, 0, 1)

    # Confine to lung region
    cam_up  *= lung_mask

    # Smooth for anatomical coherence
    cam_up   = cv2.GaussianBlur(cam_up, (15, 15), 0)
    if cam_up.max() > 1e-8:
        cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)

    # If Normal prediction → no heatmap, just return original
    if pred_class == NORMAL_CLASS_IDX:
        return img_u8.copy(), cam_up, None

    # Threshold mask
    binary_mask = (cam_up >= threshold).astype(np.uint8)

    # Build RGBA heatmap (only show above threshold)
    colored = cv2.applyColorMap(np.uint8(255 * cam_up), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    # Blend only where above threshold
    overlay  = img_u8.copy()
    roi      = binary_mask.astype(bool)
    overlay[roi] = cv2.addWeighted(
        img_u8, 1 - alpha, colored, alpha, 0)[roi]

    # Draw contour around activated region for clinical clarity
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 80, 0), 2)

    return overlay, cam_up, contours


# ── Data paths ───────────────────────────────────────────────
def collect_paths(data_dir):
    paths, labels = [], []
    for ci, cn in enumerate(CLASSES):
        folder = Path(data_dir) / cn / "images"
        if not folder.exists():
            folder = Path(data_dir) / cn
        files = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
        paths  += [str(f) for f in files]
        labels += [ci] * len(files)
    return np.array(paths), np.array(labels, dtype=np.int32)

print("Scanning dataset …")
paths, labels = collect_paths(DATA_DIR)
_, p_te, _, l_te = train_test_split(
    paths, labels, test_size=0.15, stratify=labels, random_state=42)
print(f"Test set: {len(p_te)}")

np.random.seed(42)
idx = []
for c in range(len(CLASSES)):
    c_idx = np.where(l_te == c)[0]
    idx.extend(np.random.choice(c_idx, min(2, len(c_idx)), replace=False).tolist())
idx = idx[:N_SAMPLES]

# ── Plot (4 columns: original | heatmap | overlay | prob bar) ─
fig = plt.figure(figsize=(17, 4.8 * len(idx)), facecolor="white")
fig.suptitle("Score-CAM: Chest X-Ray Affected Region Analysis",
             fontsize=15, fontweight="bold", y=1.001)

gs_outer = GridSpec(len(idx), 4, figure=fig,
                    width_ratios=[2, 2, 2, 1.4],
                    wspace=0.08, hspace=0.18)

col_titles = ["Original X-Ray", "Activation Heatmap", "Clinical Overlay", "Class Probabilities"]

for row, i in enumerate(idx):
    cls_name = CLASSES[l_te[i]]
    print(f"\n  [{row+1}/{len(idx)}] {cls_name} — {Path(p_te[i]).name}")

    raw    = tf.io.read_file(p_te[i])
    img_u8 = tf.cast(
        tf.image.resize(tf.image.decode_png(raw, channels=3), IMG_SIZE),
        tf.uint8).numpy()
    img_pre = preprocess_input(img_u8.astype(np.float32))[np.newaxis]
    lung_mask = load_lung_mask(p_te[i])

    cam, pred_cls, conf, all_probs = score_cam(img_pre)
    overlay, cam_up, contours = make_overlay(img_u8, cam, lung_mask, pred_cls)

    true_lbl = CLASSES[l_te[i]]
    pred_lbl = CLASSES[pred_cls]
    correct  = (true_lbl == pred_lbl)
    border_color = "#2E7D32" if correct else "#C62828"
    print(f"    → {pred_lbl} ({conf:.1%})  {'✓' if correct else '✗'}")

    # ── Col 0: Original ─────────────────────────────────────
    ax0 = fig.add_subplot(gs_outer[row, 0])
    ax0.imshow(img_u8)
    ax0.axis("off")
    for spine in ax0.spines.values():
        spine.set_visible(True); spine.set_color(border_color); spine.set_linewidth(3)
    ax0.set_ylabel(
        f"True: {true_lbl}\nPred: {pred_lbl}\n({conf:.1%})",
        color=border_color, fontsize=9, fontweight="bold", labelpad=6)
    if row == 0:
        ax0.set_title(col_titles[0], fontsize=11, fontweight="bold", pad=8)

    # ── Col 1: Heatmap ──────────────────────────────────────
    ax1 = fig.add_subplot(gs_outer[row, 1])
    if pred_cls != NORMAL_CLASS_IDX:
        ax1.imshow(cam_up, cmap="jet", vmin=0, vmax=1)
        # Threshold line annotation
        ax1.text(4, 210, "threshold: 0.4", color="white",
                 fontsize=7, va="bottom", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#333333", alpha=0.7))
    else:
        ax1.imshow(np.zeros((*IMG_SIZE, 3), dtype=np.uint8))
        ax1.text(112, 112, "Normal —\nno activation", color="white",
                 fontsize=10, ha="center", va="center", fontweight="bold")
    ax1.axis("off")
    if row == 0:
        ax1.set_title(col_titles[1], fontsize=11, fontweight="bold", pad=8)

    # ── Col 2: Clinical overlay ──────────────────────────────
    ax2 = fig.add_subplot(gs_outer[row, 2])
    ax2.imshow(overlay)
    ax2.axis("off")
    if pred_cls != NORMAL_CLASS_IDX:
        ax2.text(4, 14, "Red contour = affected region", color="white",
                 fontsize=7, va="top",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#BF360C", alpha=0.8))
    if row == 0:
        ax2.set_title(col_titles[2], fontsize=11, fontweight="bold", pad=8)

    # ── Col 3: Probability bar chart ─────────────────────────
    ax3 = fig.add_subplot(gs_outer[row, 3])
    sorted_idx = np.argsort(all_probs)
    probs_sorted  = all_probs[sorted_idx]
    colors_sorted = [CLASS_COLORS[j] for j in sorted_idx]
    labels_sorted = [CLASSES[j] for j in sorted_idx]
    bars = ax3.barh(range(len(CLASSES)), probs_sorted * 100,
                    color=colors_sorted, height=0.6, edgecolor="none")
    ax3.set_xlim(0, 105)
    ax3.set_yticks(range(len(CLASSES)))
    ax3.set_yticklabels(labels_sorted, fontsize=8)
    ax3.set_xlabel("Confidence (%)", fontsize=8)
    ax3.tick_params(axis="both", labelsize=8)
    ax3.spines[["top", "right"]].set_visible(False)
    # Value labels
    for bar, prob in zip(bars, probs_sorted):
        if prob > 0.02:
            ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                     f"{prob:.1%}", va="center", ha="left", fontsize=7.5,
                     fontweight="bold")
    # Highlight predicted class bar
    bars[list(sorted_idx).index(pred_cls)].set_edgecolor("black")
    bars[list(sorted_idx).index(pred_cls)].set_linewidth(1.5)
    if row == 0:
        ax3.set_title(col_titles[3], fontsize=11, fontweight="bold", pad=8)

plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"\n✅ Saved → {OUT_PATH}")