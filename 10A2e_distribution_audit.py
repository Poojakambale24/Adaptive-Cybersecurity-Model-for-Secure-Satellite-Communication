
"""
Phase 10A.2e
Data Distribution and Feature Audit

Purpose:
1. Analyse train-validation distribution shift.
2. Identify redundant temporal features.
3. Analyse anomaly-class separation.
4. Examine chronological distribution changes.
5. Examine existing model false positives.

No model retraining.
No test dataset access.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp, wasserstein_distance


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

OUT = RESULTS / "phase10a" / "distribution_audit"
OUT.mkdir(parents=True, exist_ok=True)

CHANNELS = [14, 21, 29]

print("\n========== PHASE 10A.2e START ==========")


# --------------------------------------------------
# 1. Load training and validation datasets
# --------------------------------------------------

with np.load(
    RESULTS / "phase9a1" / "train_normal.npz"
) as d:
    X_train = d["X"].astype(np.float64)
    train_start = d["start_ns"].copy()

with np.load(
    RESULTS / "phase9a1" / "validation_normal.npz"
) as d:
    X_val = d["X"].astype(np.float64)
    val_start = d["start_ns"].copy()

with np.load(
    RESULTS / "phase9c" /
    "validation_official_anomalies.npz"
) as d:
    X_operational = d["X"].astype(np.float64)

with np.load(
    RESULTS / "phase9b" / "validation_attacks.npz"
) as d:
    X_attacks = d["X"].astype(np.float64)
    attack_labels = d["y"].reshape(-1)

X_manipulation = X_attacks[attack_labels == 2]
X_replay = X_attacks[attack_labels == 3]

groups = {
    "train_normal": X_train,
    "validation_normal": X_val,
    "operational": X_operational,
    "manipulation": X_manipulation,
    "replay": X_replay
}

expected_counts = {
    "train_normal": 18947,
    "validation_normal": 17868,
    "operational": 388,
    "manipulation": 300,
    "replay": 300
}

for name, X in groups.items():

    assert X.shape == (
        expected_counts[name], 20, 3
    ), f"Unexpected shape: {name}"

    assert np.isfinite(X).all(), name

    print(name, X.shape)

assert len(train_start) == len(X_train)
assert len(val_start) == len(X_val)


# --------------------------------------------------
# 2. Channel-wise descriptive statistics
# --------------------------------------------------

channel_rows = []

for name, X in groups.items():

    for j, channel in enumerate(CHANNELS):

        values = X[:, :, j].ravel()

        channel_rows.append({
            "dataset": name,
            "channel": channel,
            "mean": values.mean(),
            "std": values.std(),
            "median": np.median(values),
            "minimum": values.min(),
            "maximum": values.max(),
            "q01": np.quantile(values, 0.01),
            "q25": np.quantile(values, 0.25),
            "q75": np.quantile(values, 0.75),
            "q99": np.quantile(values, 0.99)
        })

channel_df = pd.DataFrame(channel_rows)

channel_df.to_csv(
    OUT / "channel_statistics.csv",
    index=False
)

print("\n========== CHANNEL STATISTICS ==========")

print(
    channel_df[
        ["dataset", "channel", "mean", "std", "median"]
    ].round(6).to_string(index=False)
)


# --------------------------------------------------
# 3. Train-validation distribution shift
# --------------------------------------------------

shift_rows = []

for j, channel in enumerate(CHANNELS):

    train_values = X_train[:, :, j].ravel()
    val_values = X_val[:, :, j].ravel()

    ks = ks_2samp(train_values, val_values)

    wd = wasserstein_distance(
        train_values,
        val_values
    )

    shift_rows.append({
        "channel": channel,
        "train_mean": train_values.mean(),
        "validation_mean": val_values.mean(),
        "absolute_mean_shift": abs(
            train_values.mean() - val_values.mean()
        ),
        "train_std": train_values.std(),
        "validation_std": val_values.std(),
        "std_ratio": (
            val_values.std() /
            max(train_values.std(), 1e-12)
        ),
        "ks_statistic": ks.statistic,
        "wasserstein_distance": wd
    })

shift_df = pd.DataFrame(shift_rows)

shift_df.to_csv(
    OUT / "train_validation_distribution_shift.csv",
    index=False
)

print("\n========== DISTRIBUTION SHIFT ==========")

print(
    shift_df.round(6).to_string(index=False)
)


# --------------------------------------------------
# 4. Extract existing temporal feature definitions
# --------------------------------------------------

def extract_temporal_features(X):

    columns = []
    names = []

    t = np.arange(X.shape[1], dtype=np.float64)
    t = t - t.mean()

    denominator = np.sum(t ** 2)

    for j, channel in enumerate(CHANNELS):

        v = X[:, :, j]
        diff = np.diff(v, axis=1)

        features = {
            "mean": v.mean(axis=1),
            "std": v.std(axis=1),
            "min": v.min(axis=1),
            "max": v.max(axis=1),
            "range": np.ptp(v, axis=1),
            "median": np.median(v, axis=1),
            "slope": (v @ t) / denominator,
            "endpoint_change": v[:, -1] - v[:, 0],
            "diff_mean": diff.mean(axis=1),
            "diff_std": diff.std(axis=1),
            "abs_diff_mean": np.abs(diff).mean(axis=1),
            "abs_diff_max": np.abs(diff).max(axis=1),
            "diff_rms": np.sqrt(
                np.mean(diff ** 2, axis=1)
            )
        }

        for name, values in features.items():

            columns.append(values)
            names.append(f"ch{channel}_{name}")

    for a, b in [(0, 1), (0, 2), (1, 2)]:

        va = X[:, :, a]
        vb = X[:, :, b]

        va = va - va.mean(axis=1, keepdims=True)
        vb = vb - vb.mean(axis=1, keepdims=True)

        numerator = np.sum(va * vb, axis=1)

        denominator = np.sqrt(
            np.sum(va ** 2, axis=1) *
            np.sum(vb ** 2, axis=1)
        )

        corr = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 1e-12
        )

        columns.append(corr)

        names.append(
            f"corr_ch{CHANNELS[a]}_ch{CHANNELS[b]}"
        )

    return np.column_stack(columns), names


feature_groups = {}

for name, X in groups.items():

    F, feature_names = extract_temporal_features(X)

    assert F.shape == (len(X), 42)
    assert np.isfinite(F).all()

    feature_groups[name] = F

F_train = feature_groups["train_normal"]
F_val = feature_groups["validation_normal"]


# --------------------------------------------------
# 5. Audit all 102 combined features
# --------------------------------------------------

raw_names = [
    f"raw_t{t:02d}_ch{channel}"
    for t in range(20)
    for channel in CHANNELS
]

combined_names = raw_names + feature_names

combined_train = np.concatenate(
    [X_train.reshape(len(X_train), -1), F_train],
    axis=1
)

assert combined_train.shape == (18947, 102)

feature_std = combined_train.std(axis=0)

feature_audit = pd.DataFrame({
    "feature": combined_names,
    "mean": combined_train.mean(axis=0),
    "std": feature_std,
    "constant": feature_std <= 1e-12,
    "near_constant": feature_std <= 1e-6
})

feature_audit.to_csv(
    OUT / "combined_feature_audit.csv",
    index=False
)

print("\n========== FEATURE AUDIT ==========")

print("Total features:", len(combined_names))

print(
    "Constant features:",
    int(feature_audit["constant"].sum())
)

print(
    "Near-constant features:",
    int(feature_audit["near_constant"].sum())
)


# --------------------------------------------------
# 6. Identify highly correlated features
# --------------------------------------------------

combined_df = pd.DataFrame(
    combined_train,
    columns=combined_names
)

corr_matrix = combined_df.corr()

corr_matrix.to_csv(
    OUT / "combined_feature_correlation.csv"
)

correlated_pairs = []

for i in range(len(combined_names)):

    for j in range(i + 1, len(combined_names)):

        value = corr_matrix.iloc[i, j]

        if np.isfinite(value) and abs(value) >= 0.95:

            correlated_pairs.append({
                "feature_1": combined_names[i],
                "feature_2": combined_names[j],
                "correlation": value,
                "absolute_correlation": abs(value)
            })

pairs_df = pd.DataFrame(
    correlated_pairs,
    columns=[
        "feature_1",
        "feature_2",
        "correlation",
        "absolute_correlation"
    ]
)

pairs_df = pairs_df.sort_values(
    "absolute_correlation",
    ascending=False
)

pairs_df.to_csv(
    OUT / "highly_correlated_features.csv",
    index=False
)

print("\nHighly correlated pairs:", len(pairs_df))

print(
    pairs_df.head(20).round(6).to_string(index=False)
)


# --------------------------------------------------
# 7. Temporal feature distribution shift
# --------------------------------------------------

feature_shift_rows = []

for j, name in enumerate(feature_names):

    a = F_train[:, j]
    b = F_val[:, j]

    ks = ks_2samp(a, b).statistic

    feature_shift_rows.append({
        "feature": name,
        "train_mean": a.mean(),
        "validation_mean": b.mean(),
        "train_std": a.std(),
        "validation_std": b.std(),
        "ks_statistic": ks,
        "wasserstein_distance":
            wasserstein_distance(a, b)
    })

feature_shift_df = pd.DataFrame(
    feature_shift_rows
).sort_values(
    "ks_statistic",
    ascending=False
)

feature_shift_df.to_csv(
    OUT / "temporal_feature_distribution_shift.csv",
    index=False
)

print("\n========== TOP FEATURE SHIFTS ==========")

print(
    feature_shift_df.head(10)
    .round(6).to_string(index=False)
)


# --------------------------------------------------
# 8. Exploratory anomaly-class separation
# --------------------------------------------------

separation_rows = []

for name in [
    "operational",
    "manipulation",
    "replay"
]:

    F = feature_groups[name]

    for j, feature in enumerate(feature_names):

        normal = F_val[:, j]
        anomaly = F[:, j]

        separation_rows.append({
            "class": name,
            "feature": feature,
            "normal_mean": normal.mean(),
            "anomaly_mean": anomaly.mean(),
            "ks_statistic":
                ks_2samp(normal, anomaly).statistic
        })

separation_df = pd.DataFrame(separation_rows)

separation_df.to_csv(
    OUT / "anomaly_feature_separation.csv",
    index=False
)

print("\n========== TOP SEPARATING FEATURES ==========")

for name in [
    "operational",
    "manipulation",
    "replay"
]:

    print("\nClass:", name)

    top = separation_df[
        separation_df["class"] == name
    ].sort_values(
        "ks_statistic",
        ascending=False
    ).head(5)

    print(
        top[["feature", "ks_statistic"]]
        .round(6).to_string(index=False)
    )


# --------------------------------------------------
# 9. Chronological distribution analysis
# --------------------------------------------------

block_rows = []

for name, X, timestamps in [
    ("train_normal", X_train, train_start),
    ("validation_normal", X_val, val_start)
]:

    order = np.argsort(timestamps)

    blocks = np.array_split(order, 10)

    for block_id, indices in enumerate(blocks, 1):

        block = X[indices]

        for j, channel in enumerate(CHANNELS):

            values = block[:, :, j].ravel()

            block_rows.append({
                "dataset": name,
                "block": block_id,
                "channel": channel,
                "windows": len(indices),
                "start_ns": int(
                    timestamps[indices].min()
                ),
                "last_window_start_ns": int(
                    timestamps[indices].max()
                ),
                "mean": values.mean(),
                "std": values.std()
            })

block_df = pd.DataFrame(block_rows)

block_df.to_csv(
    OUT / "chronological_block_statistics.csv",
    index=False
)


# --------------------------------------------------
# 10. Audit existing combined-model false positives
# --------------------------------------------------

score_path = (
    RESULTS / "phase10a" / "temporal_features" /
    "combined_validation_scores.csv"
)

score_df = pd.read_csv(score_path)

assert len(score_df) == 18856

normal_scores = score_df[
    score_df["label"] == 0
].copy()

assert len(normal_scores) == len(X_val)

required = {"class_row", "anomaly_score", "prediction"}

assert required.issubset(normal_scores.columns), (
    "Score file schema differs. "
    "Check columns before mapping timestamps."
)

normal_scores = normal_scores.sort_values(
    "class_row"
)

assert np.array_equal(
    normal_scores["class_row"].to_numpy(),
    np.arange(len(X_val))
), "Normal row mapping failed."

normal_scores["start_ns"] = val_start

normal_scores = normal_scores.sort_values(
    "start_ns"
).reset_index(drop=True)

assert normal_scores["prediction"].isin([0, 1]).all()

fp_rows = []

for block_id, indices in enumerate(
    np.array_split(np.arange(len(normal_scores)), 10),
    1
):

    block = normal_scores.iloc[indices]

    fp_rows.append({
        "block": block_id,
        "normal_windows": len(block),
        "false_positives": int(
            block["prediction"].sum()
        ),
        "fpr": block["prediction"].mean(),
        "mean_anomaly_score":
            block["anomaly_score"].mean(),
        "start_ns": int(block["start_ns"].min()),
        "last_window_start_ns":
            int(block["start_ns"].max())
    })

fp_df = pd.DataFrame(fp_rows)

fp_df.to_csv(
    OUT / "chronological_false_positive_analysis.csv",
    index=False
)

assert fp_df["false_positives"].sum() == 3246

print("\n========== CHRONOLOGICAL FPR ==========")

print(
    fp_df[
        ["block", "normal_windows",
         "false_positives", "fpr"]
    ].round(6).to_string(index=False)
)


# --------------------------------------------------
# 11. Generate plots
# --------------------------------------------------

for j, channel in enumerate(CHANNELS):

    plt.figure(figsize=(9, 5))

    a = X_train[:, :, j].ravel()
    b = X_val[:, :, j].ravel()

    bins = np.histogram_bin_edges(
        np.concatenate([a, b]),
        bins=80
    )

    plt.hist(
        a, bins=bins, density=True,
        alpha=0.5, label="Train normal"
    )

    plt.hist(
        b, bins=bins, density=True,
        alpha=0.5, label="Validation normal"
    )

    plt.xlabel("Standardized telemetry value")
    plt.ylabel("Density")

    plt.title(
        f"Channel {channel}: Train vs Validation"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUT / f"channel_{channel}_distribution.png",
        dpi=200
    )

    plt.close()


plt.figure(figsize=(11, 9))

plt.imshow(
    corr_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    aspect="auto"
)

plt.colorbar(label="Pearson correlation")

plt.title(
    "Training Combined Feature Correlation"
)

plt.xlabel("Feature index")
plt.ylabel("Feature index")
plt.tight_layout()

plt.savefig(
    OUT / "feature_correlation_heatmap.png",
    dpi=200
)

plt.close()


plt.figure(figsize=(9, 5))

plt.bar(
    fp_df["block"],
    fp_df["fpr"] * 100
)

plt.axhline(
    3246 / 17868 * 100,
    linestyle="--",
    label="Overall validation FPR"
)

plt.xlabel("Chronological validation block")
plt.ylabel("False positive rate (%)")
plt.title("Combined Isolation Forest: FPR by Block")
plt.xticks(range(1, 11))
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "chronological_fpr.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 12. Save audit summary
# --------------------------------------------------

summary = {
    "training_windows": len(X_train),
    "validation_normal_windows": len(X_val),
    "temporal_features": 42,
    "combined_features": 102,
    "constant_features":
        int(feature_audit["constant"].sum()),
    "near_constant_features":
        int(feature_audit["near_constant"].sum()),
    "highly_correlated_pairs": len(pairs_df),
    "correlation_threshold": 0.95,
    "chronological_blocks": 10,
    "minimum_block_fpr": float(fp_df["fpr"].min()),
    "maximum_block_fpr": float(fp_df["fpr"].max()),
    "overall_fpr": 3246 / 17868,
    "model_retrained": False,
    "test_data_used": False
}

with open(
    OUT / "distribution_audit_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=2)

print("\n========== AUDIT SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("\nResults saved to:", OUT)

print("\nPHASE_10A2e_DISTRIBUTION_AUDIT_PASSED")

print("No model retraining performed.")
print("Previous model results preserved.")
print("Test data untouched.")
