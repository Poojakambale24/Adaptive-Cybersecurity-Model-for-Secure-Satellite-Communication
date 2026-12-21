
"""
Phase 10A.2d
Class-wise constrained threshold analysis.

Uses existing validation scores.
No model retraining.
No test data access.
Preserves previous results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "phase10a"

OUT = BASE / "classwise_threshold"
OUT.mkdir(parents=True, exist_ok=True)

MIN_RECALL = 0.80

print("\n========== PHASE 10A.2d START ==========")

# 1. Existing validation score files

models = {
    "original":
        BASE / "validation_scores.csv",

    "tuned_raw":
        BASE / "tuning" /
        "best_validation_scores.csv",

    "temporal":
        BASE / "temporal_features" /
        "temporal_validation_scores.csv",

    "combined":
        BASE / "temporal_features" /
        "combined_validation_scores.csv"
}

class_names = {
    1: "operational",
    2: "manipulation",
    3: "replay"
}

results = []

# 2. Evaluate a given threshold

def evaluate(labels, scores, threshold):

    y_true = (labels != 0).astype(int)
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    result = {
        "threshold": float(threshold),
        "precision": precision_score(
            y_true, pred, zero_division=0
        ),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "fpr": fp / (fp + tn),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    for label, name in class_names.items():

        result[f"{name}_recall"] = float(
            pred[labels == label].mean()
        )

    result["minimum_class_recall"] = min(
        result["operational_recall"],
        result["manipulation_recall"],
        result["replay_recall"]
    )

    return result


# 3. Find highest threshold satisfying recall

def recall_threshold(scores, target):

    ordered = np.sort(scores)[::-1]

    required = int(
        np.ceil(target * len(ordered))
    )

    return float(ordered[required - 1])


# 4. Compare threshold policies

for name, path in models.items():

    print(f"\nEvaluating: {name}")

    df = pd.read_csv(path)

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

    # Policy A: pooled recall >= 80%

    pooled_threshold = recall_threshold(
        scores[labels != 0],
        MIN_RECALL
    )

    pooled = evaluate(
        labels, scores, pooled_threshold
    )

    pooled.update({
        "model": name,
        "policy": "pooled_recall"
    })

    results.append(pooled)

    # Policy B: each anomaly class recall >= 80%

    class_thresholds = []

    for label in class_names:

        threshold = recall_threshold(
            scores[labels == label],
            MIN_RECALL
        )

        class_thresholds.append(threshold)

    balanced_threshold = min(class_thresholds)

    balanced = evaluate(
        labels,
        scores,
        balanced_threshold
    )

    assert (
        balanced["minimum_class_recall"]
        >= MIN_RECALL - 1e-12
    )

    balanced.update({
        "model": name,
        "policy": "classwise_recall"
    })

    results.append(balanced)

    print(
        f"Pooled FPR: "
        f"{pooled['fpr']:.6f}"
    )

    print(
        f"Class-wise FPR: "
        f"{balanced['fpr']:.6f}"
    )

    print(
        f"Operational recall: "
        f"{balanced['operational_recall']:.6f}"
    )

    print(
        f"Manipulation recall: "
        f"{balanced['manipulation_recall']:.6f}"
    )

    print(
        f"Replay recall: "
        f"{balanced['replay_recall']:.6f}"
    )


# 5. Save complete results

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUT / "classwise_threshold_comparison.csv",
    index=False
)

# 6. Compare balanced configurations

balanced_df = results_df[
    results_df["policy"] == "classwise_recall"
].sort_values(
    ["fpr", "recall"],
    ascending=[True, False]
)

balanced_df.to_csv(
    OUT / "balanced_model_comparison.csv",
    index=False
)

# 7. Plot FPR comparison

plot_df = results_df.pivot(
    index="model",
    columns="policy",
    values="fpr"
)

ax = (plot_df * 100).plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_ylabel("False Positive Rate (%)")

ax.set_title(
    "Pooled vs Class-wise Recall Constraints"
)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "threshold_policy_comparison.png",
    dpi=300
)

plt.close()

# 8. Print results

columns = [
    "model",
    "policy",
    "threshold",
    "precision",
    "recall",
    "f1",
    "fpr",
    "operational_recall",
    "manipulation_recall",
    "replay_recall"
]

print("\n========== COMPLETE COMPARISON ==========")

print(
    results_df[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n========== BALANCED MODEL RANKING ==========")

print(
    balanced_df[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nResults saved to:", OUT)

print("\nPHASE_10A2d_CLASSWISE_DIAGNOSTIC_PASSED")
print("No model retraining performed.")
print("Original results preserved.")
print("Test data untouched.")
