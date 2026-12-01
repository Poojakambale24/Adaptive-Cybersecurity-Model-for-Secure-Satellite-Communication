
"""
Phase 11A.5
Combined error analysis and scoring optimization.

Frozen DTAAD-inspired prototype.
Train-only statistical reference.
Validation-only candidate selection.
Test dataset untouched.
"""

from pathlib import Path
import importlib
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

OUT = R / "phase11a" / "score_optimization"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda")
BATCH = 128
TARGET = 0.80
EPS = 1e-8

assert torch.cuda.is_available()

arch = importlib.import_module("11A2_dtaad_model")

model = arch.SatelliteDTAAD(
    channels=3,
    hidden_dim=32,
    heads=4
).to(DEVICE)

model.load_state_dict(torch.load(
    R / "phase11a/training_seed42/dtaad_prototype_seed42.pt",
    map_location=DEVICE,
    weights_only=True
))

model.eval()

print("\n========== PHASE 11A.5 ==========")
print("Device:", DEVICE)


# ==================================================
# 2. LOAD TRAINING AND VALIDATION DATA
# ==================================================

with np.load(R / "phase9a1/train_normal.npz") as d:
    train = d["X"]

with np.load(R / "phase9a1/validation_normal.npz") as d:
    normal = d["X"]
    normal_start = d["start_ns"]
    normal_end = d["end_ns"]

with np.load(
    R / "phase9c/validation_official_anomalies.npz"
) as d:
    operational = d["X"]
    operational_start = d["start_ns"]
    operational_end = d["end_ns"]

with np.load(
    R / "phase9b/validation_attacks.npz"
) as d:

    attack_X = d["X"]
    attack_y = d["y"]

    manipulation = attack_X[attack_y == 2]
    replay = attack_X[attack_y == 3]

    manipulation_start = d["target_start_ns"][attack_y == 2]
    manipulation_end = d["target_end_ns"][attack_y == 2]

    replay_start = d["target_start_ns"][attack_y == 3]
    replay_end = d["target_end_ns"][attack_y == 3]

assert train.shape == (18947, 20, 3)

groups = [
    normal,
    operational,
    manipulation,
    replay
]

class_names = [
    "Normal",
    "Operational anomaly",
    "Telemetry manipulation",
    "Replay attack"
]

expected_counts = [
    17868, 388, 300, 300
]

assert [len(x) for x in groups] == expected_counts

for x, n in zip(groups, expected_counts):
    assert x.shape == (n, 20, 3)
    assert np.isfinite(x).all()

val = np.concatenate(groups, axis=0)

labels = np.concatenate([
    np.full(len(x), i, dtype=int)
    for i, x in enumerate(groups)
])

binary = (labels != 0).astype(int)

assert np.isfinite(train).all()
assert np.isfinite(val).all()

print("Training:", train.shape)
print("Validation:", val.shape)


# ==================================================
# 3. EXTRACT MODEL ERROR COMPONENTS
# ==================================================

def extract_errors(X):

    rows = []

    with torch.inference_mode():

        for start in range(0, len(X), BATCH):

            x = torch.as_tensor(
                X[start:start+BATCH],
                dtype=torch.float32,
                device=DEVICE
            )

            o = model(x)

            local = (
                o["local_prediction"] - x[:, -1]
            ).square()

            global_ = (
                o["global_prediction"] - x[:, -1]
            ).square()

            recon = (
                o["reconstruction"] - x[:, :-1]
            ).square()

            lm = local.mean(dim=1)
            gm = global_.mean(dim=1)
            rm = recon.mean(dim=(1, 2))

            # Use the original verified scoring function.

            original = arch.anomaly_score(x, o)

            pred_max = torch.maximum(
                local.max(dim=1).values,
                global_.max(dim=1).values
            )

            recon_max = recon.amax(dim=(1, 2))

            channel_max = (
                0.4 * local +
                0.4 * global_ +
                0.2 * recon.mean(dim=1)
            ).max(dim=1).values

            recent_recon = recon[:, -7:].mean(
                dim=(1, 2)
            )

            disagreement = (
                o["local_prediction"] -
                o["global_prediction"]
            ).square().mean(dim=1)

            features = torch.stack([
                original,
                lm,
                gm,
                rm,
                pred_max,
                recon_max,
                channel_max,
                recent_recon,
                disagreement
            ], dim=1)

            assert torch.isfinite(features).all()

            rows.append(
                features.cpu().numpy()
            )

    return np.concatenate(rows).astype(np.float64)


error_names = [
    "original",
    "local_mse",
    "global_mse",
    "reconstruction_mse",
    "prediction_max",
    "reconstruction_max",
    "channel_max",
    "recent_reconstruction",
    "prediction_disagreement"
]

print("\nExtracting training errors...")

train_errors = extract_errors(train)

# Match the original validation batching exactly.

print("Warming up validation inference...")

_ = extract_errors(normal[:128])

print("Extracting validation errors category-wise...")

val_error_groups = []

for name, group in zip(class_names, groups):

    errors = extract_errors(group)

    val_error_groups.append(errors)

    print(
        name,
        errors.shape,
        "completed"
    )

val_errors = np.concatenate(
    val_error_groups,
    axis=0
)

assert train_errors.shape == (18947, 9)
assert val_errors.shape == (18856, 9)

assert np.isfinite(train_errors).all()
assert np.isfinite(val_errors).all()


# ==================================================
# 4. VERIFY ORIGINAL VALIDATION SCORES
# ==================================================

previous = pd.read_csv(
    R / "phase11a/validation_seed42/validation_scores.csv"
)

assert len(previous) == len(val)

assert np.array_equal(
    previous["label"].to_numpy(),
    labels
), "Validation label mismatch"

expected_rows = np.concatenate([
    np.arange(len(x))
    for x in groups
])

assert np.array_equal(
    previous["class_row"].to_numpy(),
    expected_rows
), "Validation row mismatch"

expected_start = np.concatenate([
    normal_start,
    operational_start,
    manipulation_start,
    replay_start
])

expected_end = np.concatenate([
    normal_end,
    operational_end,
    manipulation_end,
    replay_end
])

assert np.array_equal(
    previous["start_ns"].to_numpy(dtype=np.int64),
    expected_start
), "Start timestamp mismatch"

assert np.array_equal(
    previous["end_ns"].to_numpy(dtype=np.int64),
    expected_end
), "End timestamp mismatch"

old_scores = previous["anomaly_score"].to_numpy(
    dtype=np.float64
)

new_scores = val_errors[:, 0]

difference = np.abs(
    old_scores - new_scores
)

close_mask = np.isclose(
    old_scores,
    new_scores,
    rtol=1e-4,
    atol=1e-7
)

print("\n========== SCORE VERIFICATION ==========")

print(
    "Maximum score difference:",
    difference.max()
)

print(
    "Mean score difference:",
    difference.mean()
)

print(
    "Scores outside tolerance:",
    int((~close_mask).sum())
)

for c, name in enumerate(class_names):

    mask = labels == c

    print(
        name,
        "| Maximum difference:",
        difference[mask].max(),
        "| Mismatches:",
        int((~close_mask[mask]).sum())
    )

verification = {
    "maximum_absolute_difference": float(
        difference.max()
    ),
    "mean_absolute_difference": float(
        difference.mean()
    ),
    "outside_tolerance": int(
        (~close_mask).sum()
    ),
    "rtol": 1e-4,
    "atol": 1e-7,
    "passed": bool(close_mask.all())
}

with open(
    OUT / "score_verification.json",
    "w"
) as f:

    json.dump(
        verification,
        f,
        indent=2
    )

if not close_mask.all():

    pd.DataFrame({
        "label": labels,
        "class_row": expected_rows,
        "previous_score": old_scores,
        "recomputed_score": new_scores,
        "absolute_difference": difference,
        "within_tolerance": close_mask
    }).to_csv(
        OUT / "score_mismatch_diagnostics.csv",
        index=False
    )

    raise RuntimeError(
        "Original score mismatch. "
        "Diagnostics saved. "
        "Optimization stopped to preserve integrity."
    )

print("Original score verification: PASSED")


# ==================================================
# 5. TRAIN-ONLY TELEMETRY REFERENCE FEATURES
# ==================================================

def telemetry_features(X):

    X = X.astype(np.float64)

    diff = np.diff(
        X,
        axis=1
    )

    return np.concatenate([
        X.mean(axis=1),
        X.std(axis=1),
        X.min(axis=1),
        X.max(axis=1),
        np.abs(diff).mean(axis=1),
        np.abs(diff).max(axis=1),
        X[:, -1] - X[:, 0]
    ], axis=1)


train_features = telemetry_features(train)
val_features = telemetry_features(val)

center = np.median(
    train_features,
    axis=0
)

q25 = np.quantile(
    train_features,
    0.25,
    axis=0
)

q75 = np.quantile(
    train_features,
    0.75,
    axis=0
)

scale = np.maximum(
    q75 - q25,
    1e-4
)

train_deviation = np.abs(
    (train_features - center) / scale
)

val_deviation = np.abs(
    (val_features - center) / scale
)

train_level = train_deviation[:, :3].mean(axis=1)
val_level = val_deviation[:, :3].mean(axis=1)

train_stat = train_deviation.mean(axis=1)
val_stat = val_deviation.mean(axis=1)

train_stat_max = train_deviation.max(axis=1)
val_stat_max = val_deviation.max(axis=1)

print("\nTrain-only reference statistics: READY")


# ==================================================
# 6. BUILD CANDIDATE ANOMALY SCORES
# ==================================================

candidates = {}

for i, name in enumerate(error_names):

    candidates[name] = val_errors[:, i]

# Preserve the exact previously saved baseline
# after successful numerical verification.

candidates["original"] = old_scores.copy()

candidates["statistical_level"] = val_level
candidates["statistical_deviation"] = val_stat
candidates["statistical_max"] = val_stat_max


def normalize(train_score, val_score):

    q95 = max(
        float(np.quantile(train_score, 0.95)),
        EPS
    )

    return np.log1p(
        np.maximum(val_score, 0) / q95
    )


local_norm = normalize(
    train_errors[:, 1],
    val_errors[:, 1]
)

global_norm = normalize(
    train_errors[:, 2],
    val_errors[:, 2]
)

recon_norm = normalize(
    train_errors[:, 3],
    val_errors[:, 3]
)

original_norm = normalize(
    train_errors[:, 0],
    val_errors[:, 0]
)

level_norm = normalize(
    train_level,
    val_level
)

stat_norm = normalize(
    train_stat,
    val_stat
)

stat_max_norm = normalize(
    train_stat_max,
    val_stat_max
)

candidates["normalized_error_mean"] = (
    local_norm +
    global_norm +
    recon_norm
) / 3

candidates["normalized_error_max"] = np.maximum.reduce([
    local_norm,
    global_norm,
    recon_norm
])

# Hybrid scoring extensions.

for w in [0.25, 0.50, 0.75]:

    tag = str(int(w * 100))

    candidates[f"hybrid_level_DL{tag}"] = (
        w * original_norm +
        (1 - w) * level_norm
    )

    candidates[f"hybrid_stat_DL{tag}"] = (
        w * original_norm +
        (1 - w) * stat_norm
    )

    candidates[f"hybrid_max_DL{tag}"] = (
        w * original_norm +
        (1 - w) * stat_max_norm
    )

candidates["hybrid_max_fusion"] = np.maximum(
    original_norm,
    stat_norm
)

assert len(candidates) == 24

print(
    "\nCandidate scoring methods:",
    len(candidates)
)


# ==================================================
# 7. THRESHOLD AND METRIC FUNCTIONS
# ==================================================

def recall_threshold(scores, mask, target):

    positives = np.sort(
        scores[mask]
    )[::-1]

    assert len(positives) > 0

    k = math.ceil(
        target * len(positives)
    )

    return float(
        positives[k - 1]
    )


def method_type(name):

    if name.startswith("hybrid"):
        return "Hybrid extension"

    if name.startswith("statistical"):
        return "Statistical baseline"

    return "Deep learning score"


def evaluate(name, scores, threshold, policy):

    pred = (
        scores >= threshold
    ).astype(int)

    fp = int(
        pred[labels == 0].sum()
    )

    tp = int(
        pred[labels != 0].sum()
    )

    return {
        "method": name,
        "method_type": method_type(name),
        "policy": policy,
        "threshold": float(threshold),
        "precision": precision_score(
            binary,
            pred,
            zero_division=0
        ),
        "recall": recall_score(
            binary,
            pred
        ),
        "f1": f1_score(
            binary,
            pred
        ),
        "fpr": fp / len(normal),
        "operational_recall": pred[
            labels == 1
        ].mean(),
        "manipulation_recall": pred[
            labels == 2
        ].mean(),
        "replay_recall": pred[
            labels == 3
        ].mean(),
        "roc_auc": roc_auc_score(
            binary,
            scores
        ),
        "average_precision": average_precision_score(
            binary,
            scores
        ),
        "fp": fp,
        "tp": tp,
        "tn": len(normal) - fp,
        "fn": int(binary.sum()) - tp
    }


# ==================================================
# 8. EVALUATE ALL SCORING CONFIGURATIONS
# ==================================================

results = []
diagnostics = []

for name, scores in candidates.items():

    assert np.isfinite(scores).all()

    pooled_threshold = recall_threshold(
        scores,
        binary == 1,
        TARGET
    )

    classwise_threshold = min(
        recall_threshold(
            scores,
            labels == c,
            TARGET
        )
        for c in [1, 2, 3]
    )

    pooled_result = evaluate(
        name,
        scores,
        pooled_threshold,
        "pooled_80"
    )

    balanced_result = evaluate(
        name,
        scores,
        classwise_threshold,
        "classwise_80"
    )

    assert pooled_result["recall"] >= TARGET

    assert min(
        balanced_result["operational_recall"],
        balanced_result["manipulation_recall"],
        balanced_result["replay_recall"]
    ) >= TARGET

    results.append(pooled_result)
    results.append(balanced_result)

    for c in [1, 2, 3]:

        mask = (
            (labels == 0) |
            (labels == c)
        )

        y = (
            labels[mask] == c
        ).astype(int)

        diagnostics.append({
            "method": name,
            "anomaly_class": c,
            "class_name": class_names[c],
            "roc_auc_vs_normal": roc_auc_score(
                y,
                scores[mask]
            ),
            "average_precision_vs_normal":
                average_precision_score(
                    y,
                    scores[mask]
                ),
            "normal_mean_score": float(
                scores[labels == 0].mean()
            ),
            "anomaly_mean_score": float(
                scores[labels == c].mean()
            )
        })

results = pd.DataFrame(results)

assert len(results) == 48

results.to_csv(
    OUT / "all_score_comparisons.csv",
    index=False
)

pd.DataFrame(diagnostics).to_csv(
    OUT / "classwise_score_diagnostics.csv",
    index=False
)

pooled = results[
    results["policy"] == "pooled_80"
].sort_values(
    ["fpr", "f1", "method"],
    ascending=[True, False, True]
)

balanced = results[
    results["policy"] == "classwise_80"
].sort_values(
    ["fpr", "f1", "method"],
    ascending=[True, False, True]
)

cols = [
    "method",
    "precision",
    "recall",
    "f1",
    "fpr",
    "operational_recall",
    "manipulation_recall",
    "replay_recall"
]

print("\n========== TOP POOLED RESULTS ==========")

print(
    pooled[cols].head(8).to_string(
        index=False
    )
)

print("\n========== TOP CLASSWISE RESULTS ==========")

print(
    balanced[cols].head(8).to_string(
        index=False
    )
)


# ==================================================
# 9. SELECT BEST CONFIGURATIONS
# ==================================================

best_pooled = pooled.iloc[0]
best_balanced = balanced.iloc[0]

# Separate pure deep learning and hybrid winners
# from statistical-only diagnostic baselines.

best_dl_pooled = pooled[
    pooled["method_type"] == "Deep learning score"
].iloc[0]

best_dl_balanced = balanced[
    balanced["method_type"] == "Deep learning score"
].iloc[0]

best_hybrid_pooled = pooled[
    pooled["method_type"] == "Hybrid extension"
].iloc[0]

best_hybrid_balanced = balanced[
    balanced["method_type"] == "Hybrid extension"
].iloc[0]

print("\n========== BEST PURE DL SCORES ==========")

print(
    pd.DataFrame([
        best_dl_pooled,
        best_dl_balanced
    ])[cols].to_string(index=False)
)

print("\n========== BEST HYBRID SCORES ==========")

print(
    pd.DataFrame([
        best_hybrid_pooled,
        best_hybrid_balanced
    ])[cols].to_string(index=False)
)


# ==================================================
# 10. RECALL SENSITIVITY ANALYSIS
# ==================================================

selected_names = list(dict.fromkeys([
    "original",
    best_pooled["method"],
    best_balanced["method"],
    best_dl_pooled["method"],
    best_dl_balanced["method"],
    best_hybrid_pooled["method"],
    best_hybrid_balanced["method"]
]))

sensitivity = []

for name in selected_names:

    scores = candidates[name]

    for target in [
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95
    ]:

        threshold = recall_threshold(
            scores,
            binary == 1,
            target
        )

        row = evaluate(
            name,
            scores,
            threshold,
            "recall_sensitivity"
        )

        row["target_recall"] = target

        sensitivity.append(row)

pd.DataFrame(sensitivity).to_csv(
    OUT / "recall_sensitivity.csv",
    index=False
)


# ==================================================
# 11. FPR SENSITIVITY ANALYSIS
# ==================================================

fpr_results = []

for name in selected_names:

    scores = candidates[name]

    normal_sorted = np.sort(
        scores[labels == 0]
    )[::-1]

    for limit in [
        0.01,
        0.02,
        0.05,
        0.10,
        0.15,
        0.20
    ]:

        allowed_fp = math.floor(
            limit * len(normal_sorted)
        )

        threshold = np.nextafter(
            normal_sorted[allowed_fp],
            np.inf
        )

        row = evaluate(
            name,
            scores,
            threshold,
            "fpr_sensitivity"
        )

        assert row["fpr"] <= limit + 1e-12

        row["target_fpr_limit"] = limit

        fpr_results.append(row)

pd.DataFrame(fpr_results).to_csv(
    OUT / "fpr_sensitivity.csv",
    index=False
)


# ==================================================
# 12. SAVE ALL SCORES AND TRAINING REFERENCES
# ==================================================

score_df = previous.drop(
    columns=[
        "prediction",
        "fixed_threshold"
    ],
    errors="ignore"
).copy()

for name, scores in candidates.items():

    score_df[name] = scores

score_df.to_csv(
    OUT / "all_candidate_scores.csv",
    index=False
)

np.savez(
    OUT / "train_reference_statistics.npz",
    feature_center=center,
    feature_scale=scale,
    error_q95=np.quantile(
        train_errors,
        0.95,
        axis=0
    ),
    level_q95=np.quantile(
        train_level,
        0.95
    ),
    stat_q95=np.quantile(
        train_stat,
        0.95
    ),
    stat_max_q95=np.quantile(
        train_stat_max,
        0.95
    )
)


# ==================================================
# 13. SAVE COMPARISON GRAPH
# ==================================================

top_names = list(dict.fromkeys(
    ["original"] +
    pooled.head(5)["method"].tolist() +
    balanced.head(5)["method"].tolist()
))

p = pooled.set_index(
    "method"
).loc[top_names]

b = balanced.set_index(
    "method"
).loc[top_names]

x = np.arange(len(top_names))

fig, ax = plt.subplots(
    figsize=(14, 7)
)

ax.bar(
    x - 0.2,
    p["fpr"] * 100,
    width=0.4,
    label="Pooled recall >= 80%"
)

ax.bar(
    x + 0.2,
    b["fpr"] * 100,
    width=0.4,
    label="Each class recall >= 80%"
)

ax.set_xticks(x)

ax.set_xticklabels(
    top_names,
    rotation=35,
    ha="right"
)

ax.set_ylabel(
    "False positive rate (%)"
)

ax.set_title(
    "Anomaly Scoring Optimization"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    OUT / "01_score_method_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 14. ORIGINAL VS OPTIMIZED COMPARISON
# ==================================================

original_result = pooled[
    pooled["method"] == "original"
].iloc[0]

comparison = pd.DataFrame([
    original_result,
    best_pooled,
    best_balanced,
    best_dl_balanced,
    best_hybrid_balanced
])

comparison["configuration"] = [
    "Original",
    "Best pooled",
    "Best classwise",
    "Best DL classwise",
    "Best hybrid classwise"
]

metric_cols = [
    "operational_recall",
    "manipulation_recall",
    "replay_recall",
    "fpr"
]

ax = comparison.set_index(
    "configuration"
)[metric_cols].mul(100).plot(
    kind="bar",
    figsize=(14, 7),
    rot=15
)

ax.set_ylabel(
    "Percentage (%)"
)

ax.set_title(
    "Original vs Optimized Scoring"
)

ax.grid(
    axis="y",
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    OUT / "02_detection_comparison.png",
    dpi=300
)

plt.close()

comparison.to_csv(
    OUT / "selected_configurations.csv",
    index=False
)


# ==================================================
# 15. FINAL SUMMARY
# ==================================================

def serialize_row(row):

    return json.loads(
        row.to_json()
    )


summary = {
    "candidate_count": len(candidates),
    "evaluated_configurations": len(results),

    "original": serialize_row(
        original_result
    ),

    "best_pooled": serialize_row(
        best_pooled
    ),

    "best_classwise": serialize_row(
        best_balanced
    ),

    "best_dl_pooled": serialize_row(
        best_dl_pooled
    ),

    "best_dl_classwise": serialize_row(
        best_dl_balanced
    ),

    "best_hybrid_pooled": serialize_row(
        best_hybrid_pooled
    ),

    "best_hybrid_classwise": serialize_row(
        best_hybrid_balanced
    ),

    "score_verification": verification,
    "model_retrained": False,
    "test_data_used": False,
    "selection_split": "validation",
    "exact_dtaad_reproduction": False
}

with open(
    OUT / "optimization_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\n========== OPTIMIZATION SUMMARY ==========")

print(
    json.dumps(
        summary,
        indent=2
    )
)

print("\nResults saved:", OUT)

print("\nPHASE_11A5_OPTIMIZATION_COMPLETED")
print("Original model weights unchanged.")
print("Existing datasets unchanged.")
print("Test data untouched.")
