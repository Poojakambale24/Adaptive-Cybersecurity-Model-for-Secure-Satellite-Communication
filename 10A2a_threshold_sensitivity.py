
"""
Phase 10A.2a
Isolation Forest threshold sensitivity analysis.

Uses existing validation scores only.
No retraining.
No test data access.
No modification of original baseline results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "results" / "phase10a"
OUT = BASE / "sensitivity"

OUT.mkdir(parents=True, exist_ok=True)

print("\n========== PHASE 10A.2a START ==========")

# 1. Load existing validation scores

df = pd.read_csv(
    BASE / "validation_scores.csv"
)

assert len(df) == 18856

assert df["label"].value_counts().to_dict() == {
    0: 17868,
    1: 388,
    2: 300,
    3: 300
}

labels = df["label"].to_numpy()
scores = df["anomaly_score"].to_numpy()

assert np.isfinite(scores).all()

y_true = (labels != 0).astype(int)

# 2. Generate threshold candidates

fpr, recall, thresholds = roc_curve(
    y_true,
    scores,
    drop_intermediate=False
)

candidates = pd.DataFrame({
    "threshold": thresholds,
    "fpr": fpr,
    "recall": recall
})

# Replace infinite threshold with a finite
# threshold above the highest observed score.

candidates.loc[
    np.isposinf(candidates["threshold"]),
    "threshold"
] = np.nextafter(scores.max(), np.inf)

# 3. Calculate metrics for selected thresholds

def evaluate_threshold(threshold):

    pred = scores >= threshold

    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    tn = int(np.sum(~pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "operational_recall": float(
            pred[labels == 1].mean()
        ),
        "manipulation_recall": float(
            pred[labels == 2].mean()
        ),
        "replay_recall": float(
            pred[labels == 3].mean()
        )
    }

# 4. Minimum FPR at different recall targets

recall_targets = [
    0.50, 0.60, 0.70,
    0.80, 0.90, 0.95
]

recall_results = []

for target in recall_targets:

    eligible = candidates[
        candidates["recall"] >= target
    ]

    if eligible.empty:
        continue

    best = eligible.sort_values(
        ["fpr", "recall", "threshold"],
        ascending=[True, False, False]
    ).iloc[0]

    result = evaluate_threshold(
        best["threshold"]
    )

    result["target_recall"] = target

    recall_results.append(result)

recall_df = pd.DataFrame(recall_results)

# 5. Maximum recall at different FPR limits

fpr_limits = [
    0.01, 0.02, 0.05,
    0.10, 0.15, 0.20
]

fpr_results = []

for limit in fpr_limits:

    eligible = candidates[
        candidates["fpr"] <= limit
    ]

    if eligible.empty:
        continue

    best = eligible.sort_values(
        ["recall", "fpr", "threshold"],
        ascending=[False, True, False]
    ).iloc[0]

    result = evaluate_threshold(
        best["threshold"]
    )

    result["fpr_limit"] = limit

    fpr_results.append(result)

fpr_df = pd.DataFrame(fpr_results)

# 6. Overall score discrimination

auc = roc_auc_score(y_true, scores)

ap = average_precision_score(
    y_true, scores
)

# 7. Save analysis tables

recall_df.to_csv(
    OUT / "recall_constraint_analysis.csv",
    index=False
)

fpr_df.to_csv(
    OUT / "fpr_constraint_analysis.csv",
    index=False
)

pd.DataFrame([{
    "roc_auc": auc,
    "average_precision": ap,
    "validation_samples": len(df),
    "test_data_used": False
}]).to_csv(
    OUT / "discrimination_summary.csv",
    index=False
)

# 8. Plot ROC curve

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    recall,
    label=f"Isolation Forest (AUC={auc:.4f})"
)

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random reference"
)

plt.scatter(
    recall_df["fpr"],
    recall_df["recall"],
    color="red",
    label="Recall targets"
)

plt.xlabel("False Positive Rate")
plt.ylabel("Recall / True Positive Rate")
plt.title("Isolation Forest - Validation ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "validation_roc_curve.png",
    dpi=300
)

plt.close()

# 9. Plot recall versus false alarm trade-off

plt.figure(figsize=(9, 6))

plt.plot(
    recall_df["recall"] * 100,
    recall_df["fpr"] * 100,
    marker="o"
)

plt.xlabel("Achieved Recall (%)")
plt.ylabel("Minimum False Positive Rate (%)")
plt.title("Recall - False Alarm Trade-off")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "recall_fpr_tradeoff.png",
    dpi=300
)

plt.close()

# 10. Print results

print("\n========== RECALL CONSTRAINT ANALYSIS ==========")

print(
    recall_df[[
        "target_recall",
        "threshold",
        "recall",
        "precision",
        "f1",
        "fpr"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n========== FPR CONSTRAINT ANALYSIS ==========")

print(
    fpr_df[[
        "fpr_limit",
        "threshold",
        "recall",
        "precision",
        "f1",
        "fpr"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n========== DISCRIMINATION SUMMARY ==========")

print(f"ROC-AUC: {auc:.6f}")
print(f"Average Precision: {ap:.6f}")

print("\nResults saved to:", OUT)

print("\nPHASE_10A2a_SENSITIVITY_PASSED")
print("Original baseline preserved.")
print("Test data untouched.")
