"""
evaluate_model.py
─────────────────────────────────────────────
Measures accuracy of the MobileNetV2 violence detection model.

Place this file in the same folder as main.py and newmodel.h5

Folder structure needed:
    test_data/
        violent/       ← put violent video/image files here
        non_violent/   ← put non-violent video/image files here

Run:
    python evaluate_model.py
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from collections import deque
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

# -----------------------------------------------------------------------
# PATCH for older models on TF 2.12+
# -----------------------------------------------------------------------
try:
    _orig = tf.keras.layers.DepthwiseConv2D.from_config
    @classmethod
    def _patched(cls, config):
        config.pop('groups', None)
        return _orig.__func__(cls, config)
    tf.keras.layers.DepthwiseConv2D.from_config = _patched
except Exception:
    pass

# -----------------------------------------------------------------------
# CONFIG — change these if needed
# -----------------------------------------------------------------------
MODEL_PATH      = "newmodel.h5"
TEST_DATA_DIR   = "test_data"
IMG_SIZE        = (128, 128)
THRESHOLD       = 0.50        # score above this = violent
FRAMES_PER_VID  = 30          # how many frames to sample per video
WINDOW_SIZE     = 10          # temporal smoothing window

# -----------------------------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------------------------
print("\n[1] Loading model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"    Model loaded: {MODEL_PATH}")
except Exception as e:
    print(f"    ERROR: {e}")
    exit(1)


# -----------------------------------------------------------------------
# HELPER — predict one video file
# -----------------------------------------------------------------------
def predict_video(filepath):
    """
    Sample FRAMES_PER_VID frames from a video,
    run model on each, average predictions.
    Returns: float score (0.0 to 1.0)
    """
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        print(f"    [SKIP] Cannot open: {filepath}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        cap.release()
        return None

    # Sample evenly spaced frames
    indices = np.linspace(0, total_frames - 1, FRAMES_PER_VID, dtype=int)
    Q = deque(maxlen=WINDOW_SIZE)

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        img = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), IMG_SIZE
        ).astype("float32") / 255.0
        pred = model.predict(np.expand_dims(img, 0), verbose=0)[0][0]
        Q.append(pred)

    cap.release()

    if not Q:
        return None

    return float(np.mean(Q))


# -----------------------------------------------------------------------
# HELPER — predict one image file
# -----------------------------------------------------------------------
def predict_image(filepath):
    img = cv2.imread(filepath)
    if img is None:
        return None
    img = cv2.resize(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB), IMG_SIZE
    ).astype("float32") / 255.0
    pred = model.predict(np.expand_dims(img, 0), verbose=0)[0][0]
    return float(pred)


# -----------------------------------------------------------------------
# COLLECT TEST FILES
# -----------------------------------------------------------------------
print("\n[2] Scanning test_data folder...")

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}

y_true   = []   # actual labels  (1=violent, 0=non-violent)
y_scores = []   # model scores   (0.0 to 1.0)
filenames = []  # for the report

for label_name, label_val in [("violent", 1), ("non_violent", 0)]:
    folder = os.path.join(TEST_DATA_DIR, label_name)
    if not os.path.exists(folder):
        print(f"    [WARNING] Folder not found: {folder}")
        continue

    files = os.listdir(folder)
    print(f"    {label_name}: {len(files)} files found")

    for fname in files:
        fpath = os.path.join(folder, fname)
        ext   = os.path.splitext(fname)[1].lower()

        if ext in VIDEO_EXTS:
            score = predict_video(fpath)
        elif ext in IMAGE_EXTS:
            score = predict_image(fpath)
        else:
            continue

        if score is None:
            continue

        y_true.append(label_val)
        y_scores.append(score)
        filenames.append(fname)
        print(f"        {fname}  →  score: {score:.4f}  "
              f"({'VIOLENT' if score > THRESHOLD else 'non-violent'})")

if not y_true:
    print("\n    ERROR: No test files found in test_data/violent or test_data/non_violent")
    print("    Please add video/image files to these folders and run again.")
    exit(1)


# -----------------------------------------------------------------------
# CALCULATE METRICS
# -----------------------------------------------------------------------
print("\n[3] Calculating metrics...")

y_pred = [1 if s > THRESHOLD else 0 for s in y_scores]

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall    = recall_score(y_true, y_pred, zero_division=0)
f1        = f1_score(y_true, y_pred, zero_division=0)
cm        = confusion_matrix(y_true, y_pred)

# True Positive, True Negative, False Positive, False Negative
tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

print("\n" + "="*50)
print("       ACCURACY REPORT")
print("="*50)
print(f"  Total test samples  : {len(y_true)}")
print(f"  Violent samples     : {sum(y_true)}")
print(f"  Non-violent samples : {len(y_true) - sum(y_true)}")
print("-"*50)
print(f"  Accuracy            : {accuracy*100:.2f}%")
print(f"  Precision           : {precision*100:.2f}%")
print(f"  Recall (Sensitivity): {recall*100:.2f}%")
print(f"  Specificity         : {specificity*100:.2f}%")
print(f"  F1 Score            : {f1*100:.2f}%")
print("-"*50)
print(f"  True Positives  (TP): {tp}")
print(f"  True Negatives  (TN): {tn}")
print(f"  False Positives (FP): {fp}  ← non-violent wrongly flagged")
print(f"  False Negatives (FN): {fn}  ← violence missed")
print("="*50)

print("\n  Full Classification Report:")
print(classification_report(y_true, y_pred,
                             target_names=["Non-Violent", "Violent"]))


# -----------------------------------------------------------------------
# SAVE RESULTS TO CSV
# -----------------------------------------------------------------------
print("[4] Saving results to accuracy_report.csv ...")

rows = []
for fname, score, true, pred in zip(filenames, y_scores, y_true, y_pred):
    rows.append({
        "filename":      fname,
        "true_label":    "violent" if true == 1 else "non_violent",
        "predicted":     "violent" if pred == 1 else "non_violent",
        "score":         round(score, 4),
        "correct":       "YES" if true == pred else "NO"
    })

df = pd.DataFrame(rows)
report_path = f"accuracy_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
df.to_csv(report_path, index=False)
print(f"    Saved: {report_path}")


# -----------------------------------------------------------------------
# PLOT 1 — Confusion Matrix
# -----------------------------------------------------------------------
print("[5] Generating plots...")

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True, fmt='d', cmap='Reds',
    xticklabels=["Non-Violent", "Violent"],
    yticklabels=["Non-Violent", "Violent"],
    linewidths=1
)
plt.title("Confusion Matrix — Violence Detection Model", fontsize=13)
plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("    Saved: confusion_matrix.png")


# -----------------------------------------------------------------------
# PLOT 2 — Metrics Bar Chart
# -----------------------------------------------------------------------
metrics = {
    "Accuracy":    accuracy,
    "Precision":   precision,
    "Recall":      recall,
    "Specificity": specificity,
    "F1 Score":    f1
}

plt.figure(figsize=(8, 5))
bars = plt.bar(metrics.keys(), [v * 100 for v in metrics.values()],
               color=["#2196F3","#4CAF50","#FF9800","#9C27B0","#F44336"],
               edgecolor="black", linewidth=0.5)

for bar, val in zip(bars, metrics.values()):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             f"{val*100:.1f}%",
             ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.ylim(0, 115)
plt.ylabel("Score (%)", fontsize=12)
plt.title("Model Performance Metrics", fontsize=13)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("metrics_chart.png", dpi=150)
plt.show()
print("    Saved: metrics_chart.png")


# -----------------------------------------------------------------------
# PLOT 3 — Score Distribution
# -----------------------------------------------------------------------
violent_scores     = [s for s, l in zip(y_scores, y_true) if l == 1]
nonviolent_scores  = [s for s, l in zip(y_scores, y_true) if l == 0]

plt.figure(figsize=(8, 5))
plt.hist(nonviolent_scores, bins=20, alpha=0.7, color='green',
         label='Non-Violent', edgecolor='black')
plt.hist(violent_scores,    bins=20, alpha=0.7, color='red',
         label='Violent',     edgecolor='black')
plt.axvline(x=THRESHOLD, color='black', linestyle='--',
            linewidth=2, label=f'Threshold ({THRESHOLD})')
plt.xlabel("Model Score (0 = safe, 1 = violent)", fontsize=12)
plt.ylabel("Number of Samples", fontsize=12)
plt.title("Score Distribution — Violent vs Non-Violent", fontsize=13)
plt.legend()
plt.tight_layout()
plt.savefig("score_distribution.png", dpi=150)
plt.show()
print("    Saved: score_distribution.png")

print("\n[DONE] Accuracy evaluation complete!")
print(f"  Accuracy: {accuracy*100:.2f}%  |  F1: {f1*100:.2f}%")
