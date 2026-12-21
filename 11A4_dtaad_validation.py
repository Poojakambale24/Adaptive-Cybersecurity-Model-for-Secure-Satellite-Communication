
"""
Phase 11A.4
Validation of the trained DTAAD-inspired prototype.

Fixed threshold calibration:
Minimize FPR subject to pooled recall >= 80%.

Validation-only preliminary evaluation.
Test dataset remains untouched.
"""

from pathlib import Path
import importlib
import json
import time
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

OUT = RESULTS / "phase11a" / "validation_seed42"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    RESULTS
    / "phase11a"
    / "training_seed42"
    / "dtaad_prototype_seed42.pt"
)

BATCH_SIZE = 128
RECALL_TARGET = 0.80

assert torch.cuda.is_available()

DEVICE = torch.device("cuda")

architecture = importlib.import_module(
    "11A2_dtaad_model"
)

SatelliteDTAAD = architecture.SatelliteDTAAD
anomaly_score = architecture.anomaly_score

print("\n========== PHASE 11A.4 ==========")
print("Device:", DEVICE)


# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

model = SatelliteDTAAD(
    channels=3,
    hidden_dim=32,
    heads=4
).to(DEVICE)

state = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state)
model.eval()

print("Trained model loaded successfully")


# --------------------------------------------------
# 3. Load validation datasets
# --------------------------------------------------

with np.load(
    RESULTS / "phase9a1/validation_normal.npz"
) as d:

    X_normal = d["X"]
    normal_start = d["start_ns"]
    normal_end = d["end_ns"]

with np.load(
    RESULTS / "phase9c/validation_official_anomalies.npz"
) as d:

    X_operational = d["X"]
    operational_start = d["start_ns"]
    operational_end = d["end_ns"]
    event_ids = d["event_id"].astype(str)

with np.load(
    RESULTS / "phase9b/validation_attacks.npz"
) as d:

    X_attacks = d["X"]
    attack_labels = d["y"]
    attack_start = d["target_start_ns"]
    attack_end = d["target_end_ns"]

manipulation_mask = attack_labels == 2
replay_mask = attack_labels == 3

X_manipulation = X_attacks[manipulation_mask]
X_replay = X_attacks[replay_mask]

assert X_normal.shape == (17868, 20, 3)
assert X_operational.shape == (388, 20, 3)
assert X_manipulation.shape == (300, 20, 3)
assert X_replay.shape == (300, 20, 3)

datasets = [
    X_normal,
    X_operational,
    X_manipulation,
    X_replay
]

class_names = [
    "Normal",
    "Operational anomaly",
    "Telemetry manipulation",
    "Replay attack"
]

for name, X in zip(class_names, datasets):

    assert np.isfinite(X).all()

    print(name, X.shape)


# --------------------------------------------------
# 4. Generate anomaly scores
# --------------------------------------------------

def generate_scores(X):

    scores = []

    with torch.inference_mode():

        for start in range(
            0, len(X), BATCH_SIZE
        ):

            batch = torch.as_tensor(
                X[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE
            )

            outputs = model(batch)

            values = anomaly_score(
                batch,
                outputs
            )

            scores.append(
                values.cpu().numpy()
            )

    scores = np.concatenate(scores)

    assert scores.shape == (len(X),)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()

    return scores


# Warm-up before measuring scoring time

_ = generate_scores(X_normal[:128])

torch.cuda.synchronize()
start_time = time.perf_counter()

score_groups = []

for name, X in zip(class_names, datasets):

    scores = generate_scores(X)

    score_groups.append(scores)

    print(
        f"{name}: "
        f"mean={scores.mean():.8f}, "
        f"median={np.median(scores):.8f}, "
        f"max={scores.max():.8f}"
    )

torch.cuda.synchronize()

scoring_seconds = (
    time.perf_counter() - start_time
)


# --------------------------------------------------
# 5. Integrate validation scores and timestamps
# --------------------------------------------------

starts = [
    normal_start,
    operational_start,
    attack_start[manipulation_mask],
    attack_start[replay_mask]
]

ends = [
    normal_end,
    operational_end,
    attack_end[manipulation_mask],
    attack_end[replay_mask]
]

events = [
    np.full(len(X_normal), ""),
    event_ids,
    np.full(len(X_manipulation), ""),
    np.full(len(X_replay), "")
]

frames = []

for label, name in enumerate(class_names):

    n = len(score_groups[label])

    frames.append(pd.DataFrame({
        "class_row": np.arange(n),
        "label": label,
        "class_name": name,
        "start_ns": starts[label],
        "end_ns": ends[label],
        "event_id": events[label],
        "anomaly_score": score_groups[label]
    }))

df = pd.concat(
    frames,
    ignore_index=True
)

df["binary_label"] = (
    df["label"] != 0
).astype(int)

assert len(df) == 18856

y_true = df["binary_label"].to_numpy()
scores = df["anomaly_score"].to_numpy()


# --------------------------------------------------
# 6. Calibrate fixed threshold
# --------------------------------------------------

positive_scores = np.sort(
    scores[y_true == 1]
)[::-1]

required_tp = math.ceil(
    RECALL_TARGET * len(positive_scores)
)

threshold = float(
    positive_scores[required_tp - 1]
)

y_pred = (
    scores >= threshold
).astype(int)

df["prediction"] = y_pred

df["fixed_threshold"] = threshold

assert recall_score(
    y_true, y_pred
) >= RECALL_TARGET


# --------------------------------------------------
# 7. Overall performance metrics
# --------------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_true, y_pred,
    zero_division=0
)

recall = recall_score(
    y_true, y_pred
)

f1 = f1_score(
    y_true, y_pred
)

fpr = fp / (fp + tn)

roc_auc = roc_auc_score(
    y_true, scores
)

ap = average_precision_score(
    y_true, scores
)

summary = {
    "model": "DTAAD-inspired prototype",
    "exact_original_reproduction": False,
    "validation_windows": len(df),
    "threshold": threshold,
    "recall_target": RECALL_TARGET,
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "false_positive_rate": float(fpr),
    "roc_auc": float(roc_auc),
    "average_precision": float(ap),
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),
    "batch_scoring_seconds": scoring_seconds,
    "mean_scoring_ms_per_window": (
        scoring_seconds * 1000 / len(df)
    ),
    "throughput_windows_per_second": (
        len(df) / scoring_seconds
    ),
    "threshold_calibration_split": "validation",
    "evaluation_split": "validation",
    "test_data_used": False
}

print("\n========== VALIDATION RESULTS ==========")

print(json.dumps(summary, indent=2))


# --------------------------------------------------
# 8. Class-wise detection performance
# --------------------------------------------------

class_results = []

for label, name in enumerate(class_names):

    subset = df[df["label"] == label]

    alerts = int(
        subset["prediction"].sum()
    )

    total = len(subset)

    class_results.append({
        "label": label,
        "class_name": name,
        "total_windows": total,
        "alerted_windows": alerts,
        "non_alerted_windows": total - alerts,
        "alert_rate": alerts / total,
        "metric_type": (
            "FPR" if label == 0 else "Recall"
        )
    })

class_df = pd.DataFrame(class_results)

print("\n========== CLASS-WISE RESULTS ==========")
print(class_df.to_string(index=False))


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

df.to_csv(
    OUT / "validation_scores.csv",
    index=False
)

class_df.to_csv(
    OUT / "classwise_results.csv",
    index=False
)

with open(
    OUT / "validation_summary.json", "w"
) as f:

    json.dump(summary, f, indent=2)


# --------------------------------------------------
# 10. Anomaly score distribution
# --------------------------------------------------

colors = [
    "steelblue",
    "darkorange",
    "firebrick",
    "purple"
]

plt.figure(figsize=(12, 6))

for name, group, color in zip(
    class_names, score_groups, colors
):

    plt.hist(
        np.log10(np.maximum(group, 1e-12)),
        bins=60,
        density=True,
        histtype="step",
        linewidth=2,
        label=name,
        color=color
    )

plt.axvline(
    np.log10(max(threshold, 1e-12)),
    color="black",
    linestyle="--",
    linewidth=2,
    label="Fixed threshold"
)

plt.xlabel("Log10 anomaly score")
plt.ylabel("Probability density")

plt.title(
    "Validation Anomaly Score Distribution"
)

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "01_score_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. Confusion matrix
# --------------------------------------------------

cm = np.array([
    [tn, fp],
    [fn, tp]
])

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(
    cm,
    cmap="Blues"
)

for i in range(2):

    for j in range(2):

        ax.text(
            j, i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            fontsize=15,
            color=(
                "white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )
        )

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels([
    "Normal", "Anomalous"
])

ax.set_yticklabels([
    "Normal", "Anomalous"
])

ax.set_xlabel("Predicted label")
ax.set_ylabel("Actual label")

ax.set_title(
    "DTAAD-Inspired Prototype\n"
    "Validation Confusion Matrix"
)

fig.colorbar(im, ax=ax)

plt.tight_layout()

plt.savefig(
    OUT / "02_confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. Precision-recall curve
# --------------------------------------------------

p, r, _ = precision_recall_curve(
    y_true,
    scores
)

plt.figure(figsize=(9, 6))

plt.plot(
    r, p,
    linewidth=2,
    label=f"Average precision = {ap:.4f}"
)

plt.scatter(
    recall,
    precision,
    color="red",
    s=65,
    label="Selected threshold"
)

plt.axhline(
    y_true.mean(),
    linestyle="--",
    color="gray",
    label="Positive prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Validation Precision-Recall Curve")

plt.xlim(0, 1.02)
plt.ylim(0, 1.02)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "03_precision_recall_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. Chronological fixed threshold visualization
# --------------------------------------------------

normal_df = df[
    df["label"] == 0
].sort_values(
    "end_ns"
).reset_index(drop=True)

timestamps = pd.to_datetime(
    normal_df["end_ns"],
    unit="ns",
    utc=True
)

normal_scores = normal_df[
    "anomaly_score"
].to_numpy()

false_alerts = normal_df[
    "prediction"
].to_numpy() == 1

plt.figure(figsize=(14, 6))

plt.scatter(
    timestamps[~false_alerts],
    normal_scores[~false_alerts],
    s=5,
    alpha=0.5,
    color="steelblue",
    label="Normal - no alert"
)

plt.scatter(
    timestamps[false_alerts],
    normal_scores[false_alerts],
    s=5,
    alpha=0.6,
    color="darkorange",
    label="Normal - false alert"
)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Fixed threshold = {threshold:.6f}"
)

plt.yscale("log")

plt.xlabel("Telemetry timestamp")
plt.ylabel("Anomaly score (log scale)")

plt.title(
    "Fixed Threshold over Chronological "
    "Normal Validation Telemetry"
)

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "04_fixed_threshold_over_time.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. Block-wise false positive analysis
# --------------------------------------------------

blocks = np.array_split(
    np.arange(len(normal_df)),
    10
)

block_results = []

for i, indices in enumerate(blocks, 1):

    subset = normal_df.iloc[indices]

    block_results.append({
        "block": i,
        "normal_windows": len(subset),
        "mean_score": float(
            subset["anomaly_score"].mean()
        ),
        "q95_score": float(
            subset["anomaly_score"].quantile(0.95)
        ),
        "fixed_threshold": threshold,
        "false_positives": int(
            subset["prediction"].sum()
        ),
        "fpr": float(
            subset["prediction"].mean()
        )
    })

block_df = pd.DataFrame(block_results)

block_df.to_csv(
    OUT / "fixed_threshold_block_analysis.csv",
    index=False
)

print("\n========== BLOCK-WISE FPR ==========")
print(block_df.to_string(index=False))

plt.figure(figsize=(11, 6))

plt.bar(
    block_df["block"],
    block_df["fpr"] * 100,
    color="steelblue"
)

plt.axhline(
    fpr * 100,
    color="red",
    linestyle="--",
    label=f"Overall FPR = {fpr * 100:.2f}%"
)

plt.xlabel("Chronological block")
plt.ylabel("False positive rate (%)")

plt.title(
    "Fixed Threshold: False Positive Rate "
    "Across Time Blocks"
)

plt.xticks(range(1, 11))
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "05_fixed_threshold_block_fpr.png",
    dpi=300
)

plt.close()

print("\nResults saved to:", OUT)

print("\nPHASE_11A4_VALIDATION_COMPLETED")
print("Model weights unchanged.")
print("Test data untouched.")
