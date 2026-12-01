
"""
Phase 10B.1
Offline Adaptive Threshold Recalibration

Fixed vs adaptive threshold comparison.
Existing Isolation Forest model.
Chronological validation-only experiment.
"""

from pathlib import Path
import json
import joblib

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
RESULTS = ROOT / "results"

OUT = RESULTS / "phase10b"
OUT.mkdir(parents=True, exist_ok=True)

N_BLOCKS = 10
INITIAL_BLOCKS = 2
TARGET_RECALL = 0.80

print("\n========== PHASE 10B.1 ==========")

# --------------------------------------------------
# 1. Load existing trained model and saved scores
# --------------------------------------------------

model = joblib.load(
    RESULTS / "phase10a/isolation_forest_seed42.joblib"
)

saved = pd.read_csv(
    RESULTS / "phase10a/validation_scores.csv"
)

assert len(saved) == 18856

# --------------------------------------------------
# 2. Load validation datasets only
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
    X_official = d["X"]
    official_start = d["start_ns"]
    official_end = d["end_ns"]
    event_ids = d["event_id"]

with np.load(
    RESULTS / "phase9b/validation_attacks.npz"
) as d:
    X_attacks = d["X"]
    attack_y = d["y"]
    attack_start = d["target_start_ns"]
    attack_end = d["target_end_ns"]

groups = [
    (0, X_normal, normal_start, normal_end),
    (1, X_official, official_start, official_end),
    (
        2,
        X_attacks[attack_y == 2],
        attack_start[attack_y == 2],
        attack_end[attack_y == 2]
    ),
    (
        3,
        X_attacks[attack_y == 3],
        attack_start[attack_y == 3],
        attack_end[attack_y == 3]
    )
]

expected_counts = {
    0: 17868,
    1: 388,
    2: 300,
    3: 300
}

# --------------------------------------------------
# 3. Verify score and timestamp alignment
# --------------------------------------------------

frames = []

for label, X, starts, ends in groups:

    assert len(X) == expected_counts[label]
    assert X.shape[1:] == (20, 3)
    assert np.isfinite(X).all()

    scores = -model.score_samples(
        X.reshape(len(X), -1)
    )

    reference = saved[
        saved["label"] == label
    ].sort_values("class_row")

    assert len(reference) == len(X)

    assert np.array_equal(
        reference["class_row"].to_numpy(),
        np.arange(len(X))
    ), f"Class {label}: row mismatch"

    assert np.allclose(
        scores,
        reference["anomaly_score"].to_numpy(),
        rtol=1e-7,
        atol=1e-9
    ), f"Class {label}: score alignment failed"

    frame = pd.DataFrame({
        "label": label,
        "class_row": np.arange(len(X)),
        "start_ns": starts,
        "end_ns": ends,
        "anomaly_score": scores
    })

    frame["event_id"] = ""

    if label == 1:
        frame["event_id"] = event_ids.astype(str)

    frames.append(frame)

    print(
        f"Class {label}: {len(X)} scores verified"
    )

df = pd.concat(
    frames, ignore_index=True
)

df["binary_label"] = (
    df["label"] != 0
).astype(int)

df = df.sort_values(
    ["end_ns", "label", "class_row"]
).reset_index(drop=True)

assert len(df) == 18856

# --------------------------------------------------
# 4. Create chronological block boundaries
#    using normal-window timestamps
# --------------------------------------------------

normal_times = np.sort(
    df.loc[df["label"] == 0, "end_ns"].to_numpy()
)

normal_blocks = np.array_split(
    normal_times, N_BLOCKS
)

boundaries = np.array([
    block[-1]
    for block in normal_blocks[:-1]
], dtype=np.int64)

df["block"] = np.searchsorted(
    boundaries,
    df["end_ns"].to_numpy(),
    side="left"
) + 1

# Keep windows from the same operational event
# out of both calibration and evaluation histories
# until that complete event has ended.

df["available_ns"] = df["end_ns"].copy()

official_mask = df["label"] == 1

event_completion = (
    df.loc[official_mask]
    .groupby("event_id")["end_ns"]
    .transform("max")
)

df.loc[
    official_mask, "available_ns"
] = event_completion.to_numpy()

print("\n========== BLOCK DISTRIBUTION ==========")

print(
    pd.crosstab(
        df["block"],
        df["label"]
    ).to_string()
)

# --------------------------------------------------
# 5. Threshold calibration function
# --------------------------------------------------

def calibrate_threshold(history):

    positives = history.loc[
        history["binary_label"] == 1,
        "anomaly_score"
    ].to_numpy()

    negatives = history.loc[
        history["binary_label"] == 0,
        "anomaly_score"
    ].to_numpy()

    if len(positives) == 0 or len(negatives) == 0:
        raise ValueError(
            "Calibration requires both classes."
        )

    # Highest threshold satisfying target recall.
    # This minimizes FPR under the recall constraint.

    required_tp = int(
        np.ceil(TARGET_RECALL * len(positives))
    )

    sorted_positive = np.sort(positives)[::-1]

    threshold = float(
        sorted_positive[required_tp - 1]
    )

    predictions = (
        history["anomaly_score"].to_numpy()
        >= threshold
    ).astype(int)

    calibration_recall = recall_score(
        history["binary_label"],
        predictions
    )

    assert calibration_recall >= TARGET_RECALL - 1e-12

    return threshold

# --------------------------------------------------
# 6. Initial calibration
# --------------------------------------------------

initial_cutoff = int(
    boundaries[INITIAL_BLOCKS - 1]
)

initial_history = df[
    (df["block"] <= INITIAL_BLOCKS)
    & (df["available_ns"] <= initial_cutoff)
].copy()

fixed_threshold = calibrate_threshold(
    initial_history
)

print("\n========== INITIAL CALIBRATION ==========")

print("Samples:", len(initial_history))
print("Fixed threshold:", fixed_threshold)

# --------------------------------------------------
# 7. Metric calculation
# --------------------------------------------------

def calculate_metrics(y, pred):

    y = np.asarray(y)
    pred = np.asarray(pred)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "precision": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),
        "recall": (
            float(tp / (tp + fn))
            if tp + fn else np.nan
        ),
        "f1": float(
            f1_score(
                y, pred, zero_division=0
            )
        ),
        "fpr": (
            float(fp / (fp + tn))
            if fp + tn else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

# --------------------------------------------------
# 8. Chronological adaptive evaluation
# --------------------------------------------------

block_results = []
evaluation_frames = []

for block_id in range(
    INITIAL_BLOCKS + 1,
    N_BLOCKS + 1
):

    current = df[
        df["block"] == block_id
    ].copy()

    cutoff = int(
        boundaries[block_id - 2]
    )

    history = df[
        (df["block"] < block_id)
        & (df["available_ns"] <= cutoff)
    ].copy()

    # Purge historical windows that overlap the
    # earliest input window of the evaluation block.

    earliest_start = int(
        current["start_ns"].min()
    )

    history = history[
        history["available_ns"] < earliest_start
    ]

    assert len(history) > 0

    assert (
        history["available_ns"].max()
        < earliest_start
    )

    adaptive_threshold = calibrate_threshold(
        history
    )

    current["fixed_threshold"] = fixed_threshold

    current["adaptive_threshold"] = (
        adaptive_threshold
    )

    current["fixed_prediction"] = (
        current["anomaly_score"] >= fixed_threshold
    ).astype(int)

    current["adaptive_prediction"] = (
        current["anomaly_score"] >= adaptive_threshold
    ).astype(int)

    y = current["binary_label"]

    fixed_metrics = calculate_metrics(
        y,
        current["fixed_prediction"]
    )

    adaptive_metrics = calculate_metrics(
        y,
        current["adaptive_prediction"]
    )

    row = {
        "block": block_id,
        "calibration_samples": len(history),
        "evaluation_samples": len(current),
        "normal_windows": int((y == 0).sum()),
        "anomaly_windows": int((y == 1).sum()),
        "mean_normal_score": current.loc[
            current["label"] == 0,
            "anomaly_score"
        ].mean(),
        "fixed_threshold": fixed_threshold,
        "adaptive_threshold": adaptive_threshold
    }

    for key, value in fixed_metrics.items():
        row[f"fixed_{key}"] = value

    for key, value in adaptive_metrics.items():
        row[f"adaptive_{key}"] = value

    block_results.append(row)
    evaluation_frames.append(current)

blocks = pd.DataFrame(block_results)

evaluation = pd.concat(
    evaluation_frames,
    ignore_index=True
)

# --------------------------------------------------
# 9. Overall performance
# --------------------------------------------------

overall_rows = []

for policy in ["fixed", "adaptive"]:

    metrics = calculate_metrics(
        evaluation["binary_label"],
        evaluation[f"{policy}_prediction"]
    )

    overall_rows.append({
        "policy": policy,
        **metrics
    })

overall = pd.DataFrame(overall_rows)

# --------------------------------------------------
# 10. Class-wise recall
# --------------------------------------------------

class_names = {
    1: "Operational anomaly",
    2: "Telemetry manipulation",
    3: "Replay attack"
}

class_rows = []

for label, name in class_names.items():

    subset = evaluation[
        evaluation["label"] == label
    ]

    class_rows.append({
        "class": name,
        "samples": len(subset),
        "fixed_recall": (
            subset["fixed_prediction"].mean()
        ),
        "adaptive_recall": (
            subset["adaptive_prediction"].mean()
        )
    })

classwise = pd.DataFrame(class_rows)

# --------------------------------------------------
# 11. Save numerical results
# --------------------------------------------------

blocks.to_csv(
    OUT / "blockwise_threshold_results.csv",
    index=False
)

evaluation.to_csv(
    OUT / "chronological_evaluation_scores.csv",
    index=False
)

overall.to_csv(
    OUT / "overall_performance_comparison.csv",
    index=False
)

classwise.to_csv(
    OUT / "classwise_recall_comparison.csv",
    index=False
)

# --------------------------------------------------
# 12. Plot fixed vs adaptive threshold
# --------------------------------------------------

plt.figure(figsize=(13, 6))

plt.plot(
    blocks["block"],
    blocks["mean_normal_score"],
    marker="o",
    linewidth=2,
    color="steelblue",
    label="Mean normal anomaly score"
)

plt.axhline(
    fixed_threshold,
    color="red",
    linestyle="--",
    linewidth=2.5,
    label="Fixed threshold"
)

plt.step(
    blocks["block"],
    blocks["adaptive_threshold"],
    where="mid",
    linewidth=2.5,
    color="seagreen",
    label="Adaptive threshold"
)

plt.scatter(
    blocks["block"],
    blocks["adaptive_threshold"],
    color="seagreen"
)

plt.xlabel("Chronological evaluation block")
plt.ylabel("Anomaly score")
plt.title(
    "Fixed vs Adaptive Threshold Recalibration"
)
plt.xticks(blocks["block"])
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "01_fixed_vs_adaptive_threshold.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 13. Plot block-wise false positive rate
# --------------------------------------------------

x = blocks["block"].to_numpy()
width = 0.35

plt.figure(figsize=(13, 6))

plt.bar(
    x - width / 2,
    blocks["fixed_fpr"] * 100,
    width,
    color="indianred",
    label="Fixed threshold"
)

plt.bar(
    x + width / 2,
    blocks["adaptive_fpr"] * 100,
    width,
    color="seagreen",
    label="Adaptive threshold"
)

plt.xlabel("Chronological evaluation block")
plt.ylabel("False positive rate (%)")
plt.title("Fixed vs Adaptive False Positive Rate")
plt.xticks(x)
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "02_fixed_vs_adaptive_fpr.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 14. Plot block-wise recall
# --------------------------------------------------

plt.figure(figsize=(13, 6))

plt.plot(
    x,
    blocks["fixed_recall"] * 100,
    marker="o",
    color="indianred",
    linewidth=2,
    label="Fixed threshold"
)

plt.plot(
    x,
    blocks["adaptive_recall"] * 100,
    marker="s",
    color="seagreen",
    linewidth=2,
    label="Adaptive threshold"
)

plt.axhline(
    TARGET_RECALL * 100,
    color="gray",
    linestyle="--",
    label="Calibration recall target"
)

plt.xlabel("Chronological evaluation block")
plt.ylabel("Anomaly recall (%)")
plt.title("Fixed vs Adaptive Anomaly Recall")
plt.xticks(x)
plt.ylim(0, 105)
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "03_fixed_vs_adaptive_recall.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 15. Overall metric comparison
# --------------------------------------------------

metric_names = [
    "precision", "recall", "f1", "fpr"
]

positions = np.arange(len(metric_names))

plt.figure(figsize=(11, 6))

for i, policy in enumerate(["fixed", "adaptive"]):

    row = overall[
        overall["policy"] == policy
    ].iloc[0]

    values = [
        row[m] * 100
        for m in metric_names
    ]

    bars = plt.bar(
        positions + (i - 0.5) * width,
        values,
        width,
        color=[
            "indianred", "seagreen"
        ][i],
        label=policy.capitalize()
    )

    plt.bar_label(
        bars,
        fmt="%.1f",
        padding=3
    )

plt.xticks(
    positions,
    ["Precision", "Recall", "F1-score", "FPR"]
)

plt.ylabel("Percentage (%)")
plt.title(
    "Overall Chronological Validation Performance"
)
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "04_detection_performance_comparison.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 16. Save experiment configuration
# --------------------------------------------------

config = {
    "model": "Original Isolation Forest",
    "total_validation_windows": len(df),
    "evaluation_windows": len(evaluation),
    "chronological_blocks": N_BLOCKS,
    "initial_calibration_blocks": INITIAL_BLOCKS,
    "calibration_recall_target": TARGET_RECALL,
    "fixed_threshold": fixed_threshold,
    "adaptive_policy": "Expanding historical calibration",
    "historical_labels_required": True,
    "model_retrained": False,
    "test_data_used": False,
    "evaluation_type": "Preliminary offline validation"
}

with open(
    OUT / "adaptive_threshold_config.json", "w"
) as f:
    json.dump(config, f, indent=2)

# --------------------------------------------------
# 17. Print results
# --------------------------------------------------

print("\n========== BLOCK-WISE RESULTS ==========")

print(
    blocks[[
        "block",
        "calibration_samples",
        "anomaly_windows",
        "fixed_threshold",
        "adaptive_threshold",
        "fixed_fpr",
        "adaptive_fpr",
        "fixed_recall",
        "adaptive_recall"
    ]].round(6).to_string(index=False)
)

print("\n========== OVERALL COMPARISON ==========")

print(
    overall.round(6).to_string(index=False)
)

print("\n========== CLASS-WISE RECALL ==========")

print(
    classwise.round(6).to_string(index=False)
)

print("\nResults saved to:", OUT)

print("\nPHASE_10B1_EXECUTION_COMPLETED")
print("Model weights unchanged.")
print("Test data untouched.")
