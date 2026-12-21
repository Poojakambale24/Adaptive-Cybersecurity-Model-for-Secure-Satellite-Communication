
"""
Fixed Threshold Visualization
Uses existing Isolation Forest baseline.

No retraining.
No test data access.
No modification of existing datasets.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import joblib

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "phase10a"

OUT = BASE / "fixed_threshold_visualization"
OUT.mkdir(parents=True, exist_ok=True)

print("\n========== FIXED THRESHOLD ANALYSIS ==========")

# 1. Load validation normal telemetry

with np.load(
    ROOT / "results" / "phase9a1" /
    "validation_normal.npz"
) as d:

    X = d["X"]
    timestamps = d["end_ns"].copy()

assert X.shape == (17868, 20, 3)
assert np.isfinite(X).all()

# 2. Load existing trained Isolation Forest

model = joblib.load(
    BASE / "isolation_forest_seed42.joblib"
)

X_flat = X.reshape(len(X), -1)

scores = -model.score_samples(X_flat)

# 3. Load existing validation results

saved = pd.read_csv(
    BASE / "validation_scores.csv"
)

assert len(saved) == 18856

# Recover the existing calibrated threshold
# from the lowest alerted validation score.

threshold = float(
    saved.loc[
        saved["prediction"] == 1,
        "anomaly_score"
    ].min()
)

# Verify that threshold reproduces saved decisions

saved_predictions = (
    saved["anomaly_score"].to_numpy() >= threshold
).astype(int)

assert np.array_equal(
    saved_predictions,
    saved["prediction"].to_numpy()
), "Threshold reproduction failed."

# 4. Verify score-to-timestamp alignment

normal = saved[saved["label"] == 0].copy()

if "class_row" in normal.columns:
    normal = normal.sort_values("class_row")

assert len(normal) == len(X)

assert np.allclose(
    scores,
    normal["anomaly_score"].to_numpy(),
    rtol=1e-7,
    atol=1e-9
), "Validation score alignment failed."

predictions = normal["prediction"].to_numpy()

assert predictions.sum() == 7520

# 5. Chronological ordering

df = pd.DataFrame({
    "timestamp": pd.to_datetime(
        timestamps,
        unit="ns",
        utc=True
    ),
    "anomaly_score": scores,
    "fixed_threshold": threshold,
    "prediction": predictions
})

df = df.sort_values(
    "timestamp"
).reset_index(drop=True)

df.to_csv(
    OUT / "chronological_fixed_threshold_scores.csv",
    index=False
)

# 6. Divide validation into chronological blocks

blocks = np.array_split(
    np.arange(len(df)),
    10
)

block_results = []

for block_id, indices in enumerate(blocks, 1):

    block = df.iloc[indices]

    block_results.append({
        "block": block_id,
        "start_time": block["timestamp"].min(),
        "end_time": block["timestamp"].max(),
        "normal_windows": len(block),
        "mean_score": block["anomaly_score"].mean(),
        "median_score": block["anomaly_score"].median(),
        "q95_score": block["anomaly_score"].quantile(0.95),
        "fixed_threshold": threshold,
        "false_positives": int(
            block["prediction"].sum()
        ),
        "fpr": block["prediction"].mean()
    })

block_df = pd.DataFrame(block_results)

block_df.to_csv(
    OUT / "fixed_threshold_block_analysis.csv",
    index=False
)

# 7. Graph 1: Actual anomaly scores vs fixed threshold

plt.figure(figsize=(14, 6))

plt.scatter(
    df["timestamp"],
    df["anomaly_score"],
    s=3,
    alpha=0.20,
    color="steelblue",
    label="Normal telemetry anomaly scores"
)

fp = df[df["prediction"] == 1]

plt.scatter(
    fp["timestamp"],
    fp["anomaly_score"],
    s=5,
    alpha=0.35,
    color="darkorange",
    label="False positive windows"
)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    linewidth=2.5,
    label=f"Fixed threshold = {threshold:.6f}"
)

plt.xlabel("Validation telemetry time")
plt.ylabel("Anomaly score")

plt.title(
    "Fixed Threshold Behaviour Over Time\n"
    "Isolation Forest - ESA-AD Mission 1"
)

plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter("%Y-%m")
)

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "01_fixed_threshold_over_time.png",
    dpi=300
)

plt.close()

# 8. Graph 2: Block-wise score distribution

plt.figure(figsize=(12, 6))

plt.plot(
    block_df["block"],
    block_df["mean_score"],
    marker="o",
    linewidth=2,
    label="Mean anomaly score"
)

plt.plot(
    block_df["block"],
    block_df["q95_score"],
    marker="s",
    linewidth=2,
    label="95th percentile of normal scores"
)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    linewidth=2.5,
    label="Fixed threshold"
)

plt.xlabel("Chronological validation block")
plt.ylabel("Anomaly score")

plt.title(
    "Changing Telemetry Score Distribution "
    "vs Constant Threshold"
)

plt.xticks(range(1, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "02_fixed_threshold_block_trend.png",
    dpi=300
)

plt.close()

# 9. Graph 3: False positive rate over time

overall_fpr = df["prediction"].mean()

plt.figure(figsize=(12, 6))

plt.bar(
    block_df["block"],
    block_df["fpr"] * 100,
    color="steelblue"
)

plt.axhline(
    overall_fpr * 100,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Overall FPR = {overall_fpr * 100:.2f}%"
)

plt.xlabel("Chronological validation block")
plt.ylabel("False positive rate (%)")

plt.title(
    "Temporal Variation in False Positives "
    "Under a Fixed Threshold"
)

plt.xticks(range(1, 11))
plt.ylim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "03_fixed_threshold_fpr_over_time.png",
    dpi=300
)

plt.close()

# 10. Save summary

summary = {
    "model": "Original Isolation Forest",
    "fixed_threshold": threshold,
    "normal_validation_windows": len(df),
    "false_positives": int(predictions.sum()),
    "overall_fpr": float(overall_fpr),
    "minimum_block_fpr": float(
        block_df["fpr"].min()
    ),
    "maximum_block_fpr": float(
        block_df["fpr"].max()
    ),
    "chronological_blocks": 10,
    "model_retrained": False,
    "test_data_used": False
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n========== BLOCK-WISE RESULTS ==========")

print(
    block_df[
        [
            "block",
            "normal_windows",
            "mean_score",
            "q95_score",
            "fixed_threshold",
            "false_positives",
            "fpr"
        ]
    ].round(6).to_string(index=False)
)

print("\n========== SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("\nResults saved to:", OUT)

print("\nFIXED_THRESHOLD_VISUALIZATION_PASSED")
print("Existing model preserved.")
print("Test data untouched.")
