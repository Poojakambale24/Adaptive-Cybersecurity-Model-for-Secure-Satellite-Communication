
"""
Phase 10A.2c
Temporal feature engineering for Isolation Forest.

Compare raw, temporal and combined representations.
Train on normal training candidates only.
Select using validation data only.
"""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
BASE = R / "phase10a"
OUT = BASE / "temporal_features"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MIN_RECALL = 0.80

print("\n========== PHASE 10A.2c START ==========")

# 1. Load datasets

def load_X(path):
    with np.load(path, allow_pickle=False) as d:
        return d["X"]


X_train = load_X(
    R / "phase9a1" / "train_normal.npz"
)

X_normal = load_X(
    R / "phase9a1" / "validation_normal.npz"
)

X_operational = load_X(
    R / "phase9c" /
    "validation_official_anomalies.npz"
)

with np.load(
    R / "phase9b" / "validation_attacks.npz",
    allow_pickle=False
) as d:

    X_attack = d["X"]
    y_attack = d["y"]

X_manipulation = X_attack[y_attack == 2]
X_replay = X_attack[y_attack == 3]

for X, count in [
    (X_train, 18947),
    (X_normal, 17868),
    (X_operational, 388),
    (X_manipulation, 300),
    (X_replay, 300)
]:
    assert X.shape == (count, 20, 3)
    assert np.isfinite(X).all()

X_val = np.concatenate([
    X_normal,
    X_operational,
    X_manipulation,
    X_replay
])

labels = np.concatenate([
    np.zeros(len(X_normal), dtype=int),
    np.ones(len(X_operational), dtype=int),
    np.full(len(X_manipulation), 2),
    np.full(len(X_replay), 3)
])

y_true = (labels != 0).astype(int)

# 2. Temporal feature extraction

def extract_temporal_features(X):

    X = X.astype(np.float64)

    diff = np.diff(X, axis=1)

    t = np.arange(X.shape[1], dtype=float)
    t = t - t.mean()

    slope = (
        X * t[None, :, None]
    ).sum(axis=1) / np.sum(t ** 2)

    features = [
        X.mean(axis=1),
        X.std(axis=1),
        X.min(axis=1),
        X.max(axis=1),
        np.ptp(X, axis=1),
        np.median(X, axis=1),
        slope,
        X[:, -1, :] - X[:, 0, :],
        diff.mean(axis=1),
        diff.std(axis=1),
        np.abs(diff).mean(axis=1),
        np.abs(diff).max(axis=1),
        np.sqrt(
            np.mean(diff ** 2, axis=1)
        )
    ]

    # Inter-channel correlations

    centered = X - X.mean(
        axis=1, keepdims=True
    )

    for a, b in [(0, 1), (0, 2), (1, 2)]:

        u = centered[:, :, a]
        v = centered[:, :, b]

        numerator = np.sum(u * v, axis=1)

        denominator = np.sqrt(
            np.sum(u ** 2, axis=1)
            * np.sum(v ** 2, axis=1)
        )

        correlation = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 1e-12
        )

        features.append(
            correlation[:, None]
        )

    result = np.concatenate(
        features, axis=1
    )

    assert np.isfinite(result).all()

    return result


train_raw = X_train.reshape(len(X_train), 60)
val_raw = X_val.reshape(len(X_val), 60)

train_temporal = extract_temporal_features(X_train)
val_temporal = extract_temporal_features(X_val)

train_combined = np.concatenate(
    [train_raw, train_temporal], axis=1
)

val_combined = np.concatenate(
    [val_raw, val_temporal], axis=1
)

print("\nFeature representations:")
print("Raw:", train_raw.shape)
print("Temporal:", train_temporal.shape)
print("Combined:", train_combined.shape)

# 3. Validation evaluation

def evaluate(scores):

    assert np.isfinite(scores).all()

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

    eligible = candidates[
        (candidates["recall"] >= MIN_RECALL)
        & np.isfinite(candidates["threshold"])
    ]

    selected = eligible.sort_values(
        ["fpr", "recall", "threshold"],
        ascending=[True, False, False]
    ).iloc[0]

    threshold = float(selected["threshold"])

    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "precision": float(
            precision_score(
                y_true, pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(y_true, pred)
        ),
        "f1": float(
            f1_score(y_true, pred)
        ),
        "fpr": float(fp / (fp + tn)),
        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "operational_recall": float(
            pred[labels == 1].mean()
        ),
        "manipulation_recall": float(
            pred[labels == 2].mean()
        ),
        "replay_recall": float(
            pred[labels == 3].mean()
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# 4. Load previously tuned raw model

raw_model = joblib.load(
    BASE / "tuning" /
    "best_isolation_forest.joblib"
)

raw_config = json.loads(
    (
        BASE / "tuning" /
        "best_configuration.json"
    ).read_text(encoding="utf-8")
)

raw_scores = -raw_model.score_samples(val_raw)

raw_result = evaluate(raw_scores)

assert np.isclose(
    raw_result["fpr"],
    raw_config["fpr"]
)

raw_result.update({
    "representation": "tuned_raw",
    "feature_count": 60,
    "n_estimators": raw_config["n_estimators"],
    "max_samples": raw_config["max_samples"],
    "max_features": raw_config["max_features"],
    "seed": SEED
})

results = [raw_result]

best_result = raw_result.copy()
best_model = raw_model
best_scores = raw_scores.copy()

# 5. Feature experiments

experiments = [
    (
        "temporal",
        train_temporal,
        val_temporal
    ),
    (
        "combined",
        train_combined,
        val_combined
    )
]

for name, train, val in experiments:

    print(f"\nTraining representation: {name}")

    model = IsolationForest(
        n_estimators=raw_config["n_estimators"],
        max_samples=raw_config["max_samples"],
        max_features=raw_config["max_features"],
        contamination="auto",
        random_state=SEED,
        n_jobs=-1
    )

    start = perf_counter()

    model.fit(train)

    training_time = perf_counter() - start

    scores = -model.score_samples(val)

    result = evaluate(scores)

    result.update({
        "representation": name,
        "feature_count": train.shape[1],
        "n_estimators": raw_config["n_estimators"],
        "max_samples": raw_config["max_samples"],
        "max_features": raw_config["max_features"],
        "seed": SEED,
        "training_time_seconds": training_time
    })

    results.append(result)

    joblib.dump(
        model,
        OUT / f"{name}_isolation_forest.joblib"
    )

    pd.DataFrame({
        "label": labels,
        "anomaly_score": scores,
        "prediction": (
            scores >= result["threshold"]
        ).astype(int)
    }).to_csv(
        OUT / f"{name}_validation_scores.csv",
        index=False
    )

    print(
        f"Recall={result['recall']:.6f} | "
        f"FPR={result['fpr']:.6f} | "
        f"F1={result['f1']:.6f} | "
        f"AP={result['average_precision']:.6f}"
    )

    if (
        result["fpr"],
        -result["recall"]
    ) < (
        best_result["fpr"],
        -best_result["recall"]
    ):

        best_result = result.copy()
        best_model = model
        best_scores = scores.copy()

# 6. Save comparison

df = pd.DataFrame(results)

df.to_csv(
    OUT / "feature_comparison.csv",
    index=False
)

joblib.dump(
    best_model,
    OUT / "best_isolation_forest.joblib"
)

best_result.update({
    "minimum_recall_constraint": MIN_RECALL,
    "selection_method":
        "minimum_validation_fpr_at_recall_0.80",
    "test_data_used": False
})

(OUT / "best_configuration.json").write_text(
    json.dumps(best_result, indent=2),
    encoding="utf-8"
)

pd.DataFrame({
    "label": labels,
    "binary_label": y_true,
    "anomaly_score": best_scores,
    "prediction": (
        best_scores >= best_result["threshold"]
    ).astype(int)
}).to_csv(
    OUT / "best_validation_scores.csv",
    index=False
)

# 7. Plot performance comparison

metrics = [
    "precision",
    "recall",
    "f1",
    "fpr",
    "average_precision"
]

ax = df.set_index(
    "representation"
)[metrics].plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_ylabel("Metric value")
ax.set_title(
    "Isolation Forest Feature Comparison"
)
ax.set_ylim(0, 1)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "feature_performance_comparison.png",
    dpi=300
)

plt.close()

# 8. Print results

print("\n========== FEATURE COMPARISON ==========")

print(
    df[[
        "representation",
        "feature_count",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "average_precision"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n========== CLASS-WISE RECALL ==========")

print(
    df[[
        "representation",
        "operational_recall",
        "manipulation_recall",
        "replay_recall"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n========== BEST CONFIGURATION ==========")

print(json.dumps(best_result, indent=2))

print("\nResults saved to:", OUT)

print("\nPHASE_10A2c_TEMPORAL_FEATURES_PASSED")
print("Original baseline preserved.")
print("Test data untouched.")
