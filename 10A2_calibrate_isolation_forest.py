
"""
Phase 10A.2
Isolation Forest validation and fixed threshold calibration.

No model retraining.
No test dataset access.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OUT = R / "phase10a"

# Preliminary experimental recall constraint.
MIN_RECALL = 0.80

print("\n========== PHASE 10A.2 START ==========")

# 1. Load trained model

model = joblib.load(
    OUT / "isolation_forest_seed42.joblib"
)

# 2. Load validation data only

with np.load(
    R / "phase9a1" / "validation_normal.npz",
    allow_pickle=False
) as d:
    X_normal = d["X"]

with np.load(
    R / "phase9c" / "validation_official_anomalies.npz",
    allow_pickle=False
) as d:
    X_operational = d["X"]

with np.load(
    R / "phase9b" / "validation_attacks.npz",
    allow_pickle=False
) as d:
    X_attack = d["X"]
    y_attack = d["y"]

X_manipulation = X_attack[y_attack == 2]
X_replay = X_attack[y_attack == 3]

groups = {
    0: X_normal,
    1: X_operational,
    2: X_manipulation,
    3: X_replay
}

names = {
    0: "Normal",
    1: "Operational anomaly",
    2: "Telemetry manipulation",
    3: "Replay attack"
}

expected = {
    0: 17868,
    1: 388,
    2: 300,
    3: 300
}

# 3. Validate input data

for label, X in groups.items():

    assert X.shape == (
        expected[label], 20, 3
    )

    assert np.isfinite(X).all()

    print(names[label], ":", len(X))

# 4. Generate anomaly scores

frames = []

for label, X in groups.items():

    X_flat = X.reshape(len(X), 60)

    scores = -model.score_samples(X_flat)

    assert np.isfinite(scores).all()

    frames.append(pd.DataFrame({
        "class_row": np.arange(len(X)),
        "label": label,
        "class_name": names[label],
        "anomaly_score": scores
    }))

df = pd.concat(frames, ignore_index=True)

assert len(df) == 18856

y_true = (df["label"].to_numpy() != 0).astype(int)
scores = df["anomaly_score"].to_numpy()

# 5. Evaluate possible thresholds

fpr, tpr, thresholds = roc_curve(
    y_true,
    scores,
    drop_intermediate=False
)

threshold_table = pd.DataFrame({
    "threshold": thresholds,
    "recall": tpr,
    "fpr": fpr
})

threshold_table = threshold_table[
    np.isfinite(threshold_table["threshold"])
].copy()

# Select minimum FPR while satisfying recall constraint.

eligible = threshold_table[
    threshold_table["recall"] >= MIN_RECALL
].copy()

if eligible.empty:
    raise RuntimeError(
        "No threshold satisfies recall constraint."
    )

best = eligible.sort_values(
    ["fpr", "recall", "threshold"],
    ascending=[True, False, False]
).iloc[0]

threshold = float(best["threshold"])

# 6. Binary anomaly prediction

y_pred = (scores >= threshold).astype(int)

df["binary_label"] = y_true
df["prediction"] = y_pred

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

metrics = {
    "threshold": threshold,
    "minimum_recall_constraint": MIN_RECALL,
    "precision": float(
        precision_score(
            y_true, y_pred, zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_true, y_pred, zero_division=0
        )
    ),
    "f1_score": float(
        f1_score(
            y_true, y_pred, zero_division=0
        )
    ),
    "average_precision": float(
        average_precision_score(y_true, scores)
    ),
    "fpr": float(fp / (fp + tn)),
    "fnr": float(fn / (fn + tp)),
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),
    "validation_samples": len(df),
    "seed": 42,
    "test_data_used": False,
    "model_retrained": False
}

# 7. Class-wise detection results

class_results = []

for label, name in names.items():

    sub = df[df["label"] == label]

    flagged = int(sub["prediction"].sum())

    class_results.append({
        "label": label,
        "class_name": name,
        "total_windows": len(sub),
        "flagged_as_anomaly": flagged,
        "not_flagged": len(sub) - flagged,
        "flagged_rate": flagged / len(sub)
    })

class_df = pd.DataFrame(class_results)

# 8. Save results

df.to_csv(
    OUT / "validation_scores.csv",
    index=False
)

threshold_table.to_csv(
    OUT / "validation_threshold_candidates.csv",
    index=False
)

class_df.to_csv(
    OUT / "validation_classwise_results.csv",
    index=False
)

(OUT / "fixed_threshold.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8"
)

# 9. Plot score distributions

plt.figure(figsize=(10, 6))

for label, name in names.items():

    sub = df[df["label"] == label]

    plt.hist(
        sub["anomaly_score"],
        bins=40,
        density=True,
        alpha=0.40,
        label=name
    )

plt.axvline(
    threshold,
    color="black",
    linestyle="--",
    label=f"Threshold = {threshold:.4f}"
)

plt.xlabel("Anomaly score")
plt.ylabel("Density")
plt.title("Isolation Forest - Validation Scores")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "validation_score_distribution.png",
    dpi=300
)

plt.close()

# 10. Plot confusion matrix

ConfusionMatrixDisplay.from_predictions(
    y_true,
    y_pred,
    labels=[0, 1],
    display_labels=["Normal", "Anomaly"],
    cmap="Blues"
)

plt.title("Isolation Forest - Validation")
plt.tight_layout()

plt.savefig(
    OUT / "validation_confusion_matrix.png",
    dpi=300
)

plt.close()

# 11. Precision-recall curve

precision, recall, _ = precision_recall_curve(
    y_true, scores
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"AP = {metrics['average_precision']:.4f}"
)

plt.scatter(
    metrics["recall"],
    metrics["precision"],
    color="red",
    label="Selected threshold"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Validation Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "validation_precision_recall.png",
    dpi=300
)

plt.close()

# 12. Print final summary

print("\n========== VALIDATION SUMMARY ==========")

print("Validation samples:", len(df))
print(f"Selected threshold: {threshold:.6f}")

for key in [
    "precision",
    "recall",
    "f1_score",
    "average_precision",
    "fpr",
    "fnr"
]:
    print(f"{key}: {metrics[key]:.6f}")

print("\nConfusion matrix:")
print([[int(tn), int(fp)], [int(fn), int(tp)]])

print("\nClass-wise results:")
print(class_df.to_string(index=False))

print("\nResults saved to:", OUT)

print("\nPHASE_10A2_CALIBRATION_PASSED")
print("Independent test evaluation pending.")
