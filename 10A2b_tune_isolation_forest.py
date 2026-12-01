
"""
Phase 10A.2b
Limited Isolation Forest hyperparameter tuning.

Training: normal training candidates only.
Selection: validation data only.
Test dataset remains untouched.
Original baseline files remain unchanged.
"""

from pathlib import Path
from itertools import product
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
OUT = BASE / "tuning"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MIN_RECALL = 0.80

print("\n========== PHASE 10A.2b START ==========")

# 1. Load data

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

# 2. Verify data

datasets = [
    (X_train, 18947),
    (X_normal, 17868),
    (X_operational, 388),
    (X_manipulation, 300),
    (X_replay, 300)
]

for X, count in datasets:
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

X_train = X_train.reshape(len(X_train), 60)
X_val = X_val.reshape(len(X_val), 60)

assert len(X_val) == 18856

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# 3. Threshold selection and evaluation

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

    if eligible.empty:
        raise RuntimeError(
            "Recall constraint not satisfied."
        )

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
            average_precision_score(
                y_true, scores
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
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


# 4. Re-evaluate original saved baseline

original_model = joblib.load(
    BASE / "isolation_forest_seed42.joblib"
)

original_scores = -original_model.score_samples(
    X_val
)

original = evaluate(original_scores)

original_config = json.loads(
    (BASE / "fixed_threshold.json").read_text(
        encoding="utf-8"
    )
)

assert np.isclose(
    original["fpr"],
    original_config["fpr"],
    atol=1e-10
)

assert np.isclose(
    original["threshold"],
    original_config["threshold"],
    atol=1e-10
)

original.update({
    "experiment": "original",
    "n_estimators": 200,
    "max_samples": 256,
    "max_features": 1.0,
    "seed": SEED
})

print("\nOriginal baseline verified.")
print(f"Original FPR: {original['fpr']:.6f}")

# 5. Define limited search space

configs = list(product(
    [200, 500],
    [256, 1024, 4096],
    [0.5, 1.0]
))

print("\nTotal configurations:", len(configs))

results = [original]

best_result = original.copy()
best_model = original_model
best_scores = original_scores.copy()

# Selection:
# Minimum FPR, then maximum recall,
# then maximum threshold.

def rank(result):
    return (
        result["fpr"],
        -result["recall"],
        -result["threshold"]
    )


# 6. Run tuning experiments

for i, (trees, samples, features) in enumerate(
    configs, start=1
):

    print(
        f"\n[{i}/{len(configs)}] "
        f"Trees={trees}, "
        f"Samples={samples}, "
        f"Features={features}"
    )

    model = IsolationForest(
        n_estimators=trees,
        max_samples=samples,
        max_features=features,
        contamination="auto",
        random_state=SEED,
        n_jobs=-1
    )

    start = perf_counter()

    model.fit(X_train)

    training_time = perf_counter() - start

    scores = -model.score_samples(X_val)

    result = evaluate(scores)

    result.update({
        "experiment": f"config_{i:02d}",
        "n_estimators": trees,
        "max_samples": samples,
        "max_features": features,
        "seed": SEED,
        "training_time_seconds": training_time
    })

    results.append(result)

    print(
        f"Recall={result['recall']:.4f} | "
        f"FPR={result['fpr']:.4f} | "
        f"F1={result['f1']:.4f} | "
        f"AP={result['average_precision']:.4f}"
    )

    if rank(result) < rank(best_result):

        best_result = result.copy()
        best_model = model
        best_scores = scores.copy()

        print("New best configuration.")

# 7. Save all experiment results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["fpr", "recall", "threshold"],
    ascending=[True, False, False]
)

results_df.to_csv(
    OUT / "hyperparameter_results.csv",
    index=False
)

# 8. Save best validation-selected model

joblib.dump(
    best_model,
    OUT / "best_isolation_forest.joblib"
)

best_result.update({
    "minimum_recall_constraint": MIN_RECALL,
    "selection_method":
        "minimum_validation_fpr_at_recall_0.80",
    "test_data_used": False,
    "original_fpr": original["fpr"],
    "fpr_reduction_percentage_points":
        (original["fpr"] - best_result["fpr"]) * 100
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

# 9. Plot configurations

plt.figure(figsize=(11, 7))

plt.barh(
    results_df["experiment"],
    results_df["fpr"] * 100
)

plt.axvline(
    original["fpr"] * 100,
    color="red",
    linestyle="--",
    label="Original baseline"
)

plt.xlabel("False Positive Rate (%)")
plt.title(
    "Isolation Forest Hyperparameter Tuning\n"
    "Minimum Recall Constraint: 80%"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "hyperparameter_fpr_comparison.png",
    dpi=300
)

plt.close()

# 10. Print comparison

print("\n========== ALL CONFIGURATIONS ==========")

print(
    results_df[[
        "experiment",
        "n_estimators",
        "max_samples",
        "max_features",
        "recall",
        "fpr",
        "f1",
        "average_precision"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n========== BEST CONFIGURATION ==========")

print(json.dumps(best_result, indent=2))

print("\n========== ORIGINAL VS BEST ==========")

for metric in [
    "precision",
    "recall",
    "f1",
    "fpr",
    "roc_auc",
    "average_precision"
]:

    print(
        f"{metric}: "
        f"{original[metric]:.6f} -> "
        f"{best_result[metric]:.6f}"
    )

print("\nResults saved to:", OUT)

print("\nPHASE_10A2b_TUNING_PASSED")
print("Original baseline preserved.")
print("Test data untouched.")
