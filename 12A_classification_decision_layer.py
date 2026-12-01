
"""
Phase 12A
Satellite anomaly classification and abstention.

Training: labelled abnormal training windows.
Selection: validation only.
Integrated evaluation: chronological validation.
Independent test untouched.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

OUT = R / "phase12a"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
START = time.perf_counter()

CLASSES = [
    "Operational anomaly",
    "Telemetry manipulation",
    "Replay attack"
]

print("\n========== PHASE 12A ==========")
print("XGBoost version:", xgb.__version__)


# ==================================================
# 2. LOAD VERIFIED DATA
# ==================================================

def load_split(split):

    with np.load(
        R / "phase9c"
        / f"{split}_official_anomalies.npz"
    ) as d:

        operational = d["X"].astype(np.float32)

    with np.load(
        R / "phase9b"
        / f"{split}_attacks.npz"
    ) as d:

        X = d["X"].astype(np.float32)
        y = d["y"]

        manipulation = X[y == 2]
        replay = X[y == 3]

    groups = [
        operational,
        manipulation,
        replay
    ]

    X = np.concatenate(groups)

    y = np.concatenate([
        np.full(len(g), i, dtype=int)
        for i, g in enumerate(groups)
    ])

    assert X.shape[1:] == (20, 3)
    assert np.isfinite(X).all()

    return X, y, groups


X_train, y_train, train_groups = load_split(
    "train"
)

X_val, y_val, val_groups = load_split(
    "validation"
)

assert [len(g) for g in train_groups] == [
    552, 300, 300
]

assert [len(g) for g in val_groups] == [
    388, 300, 300
]

with np.load(
    R / "phase9a1"
    / "validation_normal.npz"
) as d:

    X_normal = d["X"].astype(np.float32)

assert X_normal.shape == (17868, 20, 3)

print("Training anomalies:", X_train.shape)
print("Validation anomalies:", X_val.shape)
print("Validation normal:", X_normal.shape)


# ==================================================
# 3. TELEMETRY FEATURE EXTRACTION
# ==================================================

def extract_features(X):

    X = X.astype(np.float64)

    diff = np.diff(X, axis=1)
    diff2 = np.diff(diff, axis=1)

    t = np.arange(X.shape[1], dtype=float)
    t -= t.mean()

    slope = (
        X * t[None, :, None]
    ).sum(axis=1) / np.square(t).sum()

    blocks = []
    names = []

    channels = [14, 21, 29]

    def add(name, values):

        blocks.append(values)

        names.extend([
            f"{name}_ch{c}"
            for c in channels
        ])

    add("mean", X.mean(axis=1))
    add("std", X.std(axis=1))
    add("median", np.median(X, axis=1))
    add("min", X.min(axis=1))
    add("max", X.max(axis=1))
    add("range", np.ptp(X, axis=1))
    add("slope", slope)

    add(
        "endpoint_change",
        X[:, -1] - X[:, 0]
    )

    add(
        "diff_mean",
        diff.mean(axis=1)
    )

    add(
        "diff_std",
        diff.std(axis=1)
    )

    add(
        "abs_diff_mean",
        np.abs(diff).mean(axis=1)
    )

    add(
        "abs_diff_max",
        np.abs(diff).max(axis=1)
    )

    add(
        "diff_rms",
        np.sqrt(
            np.square(diff).mean(axis=1)
        )
    )

    add(
        "curvature",
        np.abs(diff2).mean(axis=1)
    )

    # General half-window change features.
    # No hard-coded synthetic attack boundary.

    add(
        "half_mean_change",
        X[:, 10:].mean(axis=1)
        - X[:, :10].mean(axis=1)
    )

    add(
        "half_std_change",
        X[:, 10:].std(axis=1)
        - X[:, :10].std(axis=1)
    )

    # Cross-channel relationships.

    for a, b in [(0, 1), (0, 2), (1, 2)]:

        u = X[:, :, a]
        v = X[:, :, b]

        u = u - u.mean(axis=1, keepdims=True)
        v = v - v.mean(axis=1, keepdims=True)

        denominator = np.sqrt(
            np.square(u).sum(axis=1)
            * np.square(v).sum(axis=1)
        )

        correlation = np.divide(
            (u * v).sum(axis=1),
            denominator,
            out=np.zeros(len(X)),
            where=denominator > 1e-12
        )

        blocks.append(
            correlation[:, None]
        )

        names.append(
            f"corr_ch{channels[a]}"
            f"_ch{channels[b]}"
        )

    F = np.concatenate(
        blocks,
        axis=1
    ).astype(np.float32)

    assert np.isfinite(F).all()

    return F, names


F_train, feature_names = extract_features(
    X_train
)

F_val, _ = extract_features(X_val)

F_normal, _ = extract_features(X_normal)

print("Features per window:", len(feature_names))

with open(
    OUT / "feature_names.json", "w"
) as f:

    json.dump(feature_names, f, indent=2)


# ==================================================
# 4. CLASS BALANCING
# ==================================================

counts = np.bincount(y_train)

weights = len(y_train) / (
    len(CLASSES) * counts
)

sample_weights = weights[y_train]

print("Class counts:", counts)
print("Class weights:", weights)


# ==================================================
# 5. CONTROLLED MODEL COMPARISON
# ==================================================

configs = [
    {
        "name": "C1_BASE",
        "max_depth": 3,
        "n_estimators": 150,
        "learning_rate": 0.05
    },
    {
        "name": "C2_SHALLOW",
        "max_depth": 2,
        "n_estimators": 250,
        "learning_rate": 0.05
    },
    {
        "name": "C3_MEDIUM",
        "max_depth": 4,
        "n_estimators": 200,
        "learning_rate": 0.05
    },
    {
        "name": "C4_REGULARIZED",
        "max_depth": 3,
        "n_estimators": 300,
        "learning_rate": 0.03,
        "reg_lambda": 5.0,
        "min_child_weight": 5
    },
    {
        "name": "C5_DEEP",
        "max_depth": 5,
        "n_estimators": 200,
        "learning_rate": 0.03
    },
    {
        "name": "C6_COMPACT",
        "max_depth": 3,
        "n_estimators": 100,
        "learning_rate": 0.10
    }
]

results = []
models = {}

for cfg in configs:

    params = {
        k: v
        for k, v in cfg.items()
        if k != "name"
    }

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cpu",
        random_state=SEED,
        n_jobs=4,
        subsample=0.9,
        colsample_bytree=0.9,
        **params
    )

    begin = time.perf_counter()

    model.fit(
        F_train,
        y_train,
        sample_weight=sample_weights
    )

    elapsed = time.perf_counter() - begin

    pred = model.predict(F_val)

    row = {
        **cfg,

        "accuracy": accuracy_score(
            y_val, pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_val, pred
        ),

        "macro_f1": f1_score(
            y_val,
            pred,
            average="macro"
        ),

        "training_seconds": elapsed
    }

    results.append(row)

    models[cfg["name"]] = model

    print(
        cfg["name"],
        "| Accuracy:",
        round(row["accuracy"], 4),
        "| Macro F1:",
        round(row["macro_f1"], 4)
    )

comparison = pd.DataFrame(results).sort_values(
    ["macro_f1", "balanced_accuracy"],
    ascending=False
)

comparison.to_csv(
    OUT / "classifier_comparison.csv",
    index=False
)

best_name = comparison.iloc[0]["name"]

best = models[best_name]

best.save_model(
    OUT / "best_classifier.json"
)

print("\nBest classifier:", best_name)


# ==================================================
# 6. STANDALONE CLASSIFICATION
# ==================================================

prob = best.predict_proba(F_val)

assert np.isfinite(prob).all()

assert np.allclose(
    prob.sum(axis=1),
    1.0,
    atol=1e-5
)

pred = prob.argmax(axis=1)
confidence = prob.max(axis=1)

report = classification_report(
    y_val,
    pred,
    labels=[0, 1, 2],
    target_names=CLASSES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).T.to_csv(
    OUT / "classification_report.csv"
)

cm = confusion_matrix(
    y_val,
    pred,
    labels=[0, 1, 2]
)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_val,
        pred,
        labels=[0, 1, 2],
        target_names=CLASSES,
        zero_division=0
    )
)


# ==================================================
# 7. ABSTENTION THRESHOLD ANALYSIS
# ==================================================

thresholds = np.arange(
    0.35, 1.00, 0.05
)

abstention_rows = []

for threshold in thresholds:

    accepted = confidence >= threshold

    coverage = accepted.mean()

    selective_accuracy = (
        accuracy_score(
            y_val[accepted],
            pred[accepted]
        )
        if accepted.any()
        else 0.0
    )

    # Rejected samples count as missed
    # classifications in overall macro F1.

    abstained_pred = np.where(
        accepted,
        pred,
        -1
    )

    macro_f1 = f1_score(
        y_val,
        abstained_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    class_coverage = [
        accepted[y_val == c].mean()
        for c in range(3)
    ]

    abstention_rows.append({
        "threshold": float(threshold),
        "coverage": float(coverage),
        "selective_accuracy": selective_accuracy,
        "macro_f1_with_abstention": macro_f1,
        "accepted": int(accepted.sum()),
        "uncertain": int((~accepted).sum()),
        "operational_coverage": class_coverage[0],
        "manipulation_coverage": class_coverage[1],
        "replay_coverage": class_coverage[2]
    })

abstention = pd.DataFrame(abstention_rows)

abstention.to_csv(
    OUT / "abstention_threshold_comparison.csv",
    index=False
)

# Predefined minimum 80% coverage
# overall and for each anomaly category.

eligible = abstention[
    (abstention["coverage"] >= 0.80)
    &
    (abstention["operational_coverage"] >= 0.80)
    &
    (abstention["manipulation_coverage"] >= 0.80)
    &
    (abstention["replay_coverage"] >= 0.80)
]

if len(eligible):

    selected = eligible.sort_values(
        [
            "selective_accuracy",
            "macro_f1_with_abstention",
            "coverage"
        ],
        ascending=False
    ).iloc[0]

    confidence_threshold = float(
        selected["threshold"]
    )

    threshold_status = "coverage_constraint_met"

else:

    confidence_threshold = 1.0 / 3.0

    threshold_status = (
        "fallback_no_effective_abstention"
    )

print(
    "\nSelected confidence threshold:",
    confidence_threshold
)

print("Selection status:", threshold_status)

print(
    abstention.to_string(index=False)
)


# ==================================================
# 8. FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": best.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    OUT / "feature_importance.csv",
    index=False
)


# ==================================================
# 9. PREPARE INTEGRATED CLASSIFICATION
# ==================================================

# Classifier receives telemetry features only.
# No event ID, timestamp, true label or attack
# generation parameters used as input features.

all_features = np.concatenate([
    F_normal,
    F_val
])

all_prob = best.predict_proba(
    all_features
)

all_confidence = all_prob.max(axis=1)

# Convert classifier labels 0,1,2
# to dataset anomaly labels 1,2,3.

all_class = all_prob.argmax(axis=1) + 1

all_class = np.where(
    all_confidence >= confidence_threshold,
    all_class,
    4
)

all_labels = np.concatenate([
    np.zeros(len(F_normal), dtype=int),
    y_val + 1
])

all_rows = np.concatenate([
    np.arange(len(F_normal)),
    *[
        np.arange(len(g))
        for g in val_groups
    ]
])

class_predictions = pd.DataFrame({
    "label": all_labels,
    "class_row": all_rows,
    "classifier_prediction": all_class,
    "classifier_confidence": all_confidence,
    "prob_operational": all_prob[:, 0],
    "prob_manipulation": all_prob[:, 1],
    "prob_replay": all_prob[:, 2]
})

assert not class_predictions.duplicated(
    ["label", "class_row"]
).any()


# ==================================================
# 10. LOAD DETECTOR PREDICTIONS
# ==================================================

families = [
    (
        "DTAAD-inspired",
        R / "phase11a"
        / "adaptive_optimization"
    ),
    (
        "PatchAD-inspired",
        R / "phase11b"
        / "adaptive_optimization"
    )
]

integrated_results = []

display_names = [
    "Normal",
    "Operational",
    "Manipulation",
    "Replay",
    "Uncertain"
]


def plot_matrix(matrix, title, filename, names):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_xticks(
        range(len(names)),
        names,
        rotation=25,
        ha="right"
    )

    ax.set_yticks(
        range(len(names)),
        names
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)

    fig.colorbar(image, ax=ax)

    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=300)
    plt.close()


for family, folder in families:

    detector = pd.read_csv(
        folder / "chronological_predictions.csv",
        low_memory=False
    )

    policies = pd.read_csv(
        folder / "selected_policy_comparison.csv"
    )

    # Support existing prediction column names.

    possible_columns = [
        "prediction",
        "pred",
        "binary_prediction",
        "predicted_label",
        "predicted",
        "y_pred",
        "alert"
    ]

    pred_col = next(
        (
            c for c in possible_columns
            if c in detector.columns
        ),
        None
    )

    if pred_col is None:

        raise ValueError(
            "Detector prediction column not found. "
            f"Available columns: "
            f"{detector.columns.tolist()}"
        )

    for configuration in [
        "DL_pooled",
        "DL_classwise"
    ]:

        chosen = policies[
            policies["configuration"]
            == configuration
        ].iloc[0]

        # Evaluate both fixed and selected policies.

        policy_names = list(dict.fromkeys([
            "fixed",
            chosen["policy"]
        ]))

        for policy in policy_names:

            subset = detector[
                (
                    detector["configuration"]
                    == configuration
                )
                &
                (
                    detector["policy"]
                    == policy
                )
            ].copy()

            assert len(subset) == 11320

            merged = subset.merge(
                class_predictions,
                on=["label", "class_row"],
                how="left",
                validate="one_to_one"
            )

            assert merged[
                "classifier_prediction"
            ].notna().all()

            alert = merged[pred_col].to_numpy()

            assert set(
                np.unique(alert)
            ).issubset({0, 1})

            truth = merged["label"].to_numpy()

            decision = np.where(
                alert == 0,
                0,
                merged[
                    "classifier_prediction"
                ].to_numpy()
            ).astype(int)

            merged["final_decision"] = decision

            detected = alert == 1

            accepted = (
                detected & (decision != 4)
            )

            true_anomaly = truth != 0

            detected_anomaly = (
                detected & true_anomaly
            )

            accepted_anomaly = (
                accepted & true_anomaly
            )

            correct_type = (
                accepted_anomaly
                & (truth == decision)
            )

            normal_alerts = (
                detected & (truth == 0)
            )

            normal_uncertain = (
                normal_alerts
                & (decision == 4)
            )

            row = {
                "family": family,
                "configuration": configuration,
                "policy": policy,

                "confidence_threshold":
                    confidence_threshold,

                "evaluation_windows": len(truth),

                "detector_recall":
                    detected_anomaly.sum()
                    / true_anomaly.sum(),

                "detector_fpr":
                    normal_alerts.sum()
                    / (truth == 0).sum(),

                "end_to_end_accuracy":
                    accuracy_score(truth, decision),

                "end_to_end_macro_f1":
                    f1_score(
                        truth,
                        decision,
                        labels=[0, 1, 2, 3],
                        average="macro",
                        zero_division=0
                    ),

                "end_to_end_anomaly_macro_f1":
                    f1_score(
                        truth,
                        decision,
                        labels=[1, 2, 3],
                        average="macro",
                        zero_division=0
                    ),

                "alert_coverage":
                    accepted.sum()
                    / max(detected.sum(), 1),

                "detected_anomaly_coverage":
                    accepted_anomaly.sum()
                    / max(detected_anomaly.sum(), 1),

                "accepted_anomaly_type_accuracy":
                    correct_type.sum()
                    / max(accepted_anomaly.sum(), 1),

                "correct_type_recall":
                    correct_type.sum()
                    / true_anomaly.sum(),

                "uncertain_alerts":
                    int((decision == 4).sum()),

                "false_normal_alerts":
                    int(normal_alerts.sum()),

                "false_alerts_marked_uncertain":
                    int(normal_uncertain.sum()),

                "false_alerts_assigned_anomaly_type":
                    int(
                        normal_alerts.sum()
                        - normal_uncertain.sum()
                    )
            }

            integrated_results.append(row)

            tag = (
                family.replace("-inspired", "")
                + "_" + configuration
                + "_" + policy
            )

            merged.to_csv(
                OUT / f"{tag}_predictions.csv",
                index=False
            )

            matrix = confusion_matrix(
                truth,
                decision,
                labels=[0, 1, 2, 3, 4]
            )

            pd.DataFrame(
                matrix,
                index=display_names,
                columns=display_names
            ).to_csv(
                OUT / f"{tag}_confusion.csv"
            )

            plot_matrix(
                matrix,
                f"Integrated decision: {tag}",
                f"{tag}_confusion.png",
                display_names
            )


# ==================================================
# 11. SAVE INTEGRATED COMPARISON
# ==================================================

integrated = pd.DataFrame(
    integrated_results
)

integrated.to_csv(
    OUT / "integrated_decision_comparison.csv",
    index=False
)

print("\n========== INTEGRATED DECISION RESULTS ==========")

print(
    integrated[[
        "family",
        "configuration",
        "policy",
        "detector_recall",
        "detector_fpr",
        "end_to_end_anomaly_macro_f1",
        "correct_type_recall",
        "uncertain_alerts",
        "false_alerts_assigned_anomaly_type"
    ]].to_string(index=False)
)


# ==================================================
# 12. VISUALIZATIONS
# ==================================================

plot_matrix(
    cm,
    "Standalone anomaly classification",
    "01_classification_confusion.png",
    CLASSES
)

ax = comparison.set_index("name")[[
    "accuracy",
    "balanced_accuracy",
    "macro_f1"
]].mul(100).plot(
    kind="bar",
    figsize=(11, 6),
    rot=15
)

ax.set_ylabel("Percentage (%)")
ax.set_title("Classifier configuration comparison")
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    OUT / "02_classifier_comparison.png",
    dpi=300
)
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    abstention["threshold"],
    abstention["coverage"] * 100,
    marker="o",
    label="Coverage"
)

ax.plot(
    abstention["threshold"],
    abstention["selective_accuracy"] * 100,
    marker="s",
    label="Selective accuracy"
)

ax.axvline(
    confidence_threshold,
    linestyle="--",
    label="Selected threshold"
)

ax.set_xlabel("Confidence threshold")
ax.set_ylabel("Percentage (%)")
ax.set_title("Confidence-based abstention trade-off")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    OUT / "03_abstention_tradeoff.png",
    dpi=300
)
plt.close()

ax = importance.head(15).sort_values(
    "importance"
).plot(
    x="feature",
    y="importance",
    kind="barh",
    figsize=(10, 7),
    legend=False
)

ax.set_title("Top 15 classifier features")

plt.tight_layout()
plt.savefig(
    OUT / "04_feature_importance.png",
    dpi=300
)
plt.close()


# ==================================================
# 13. FINAL SUMMARY
# ==================================================

summary = {
    "phase": "12A",

    "classifier": "XGBoost",

    "best_configuration": best_name,

    "configurations_evaluated": len(configs),

    "training_anomalies": len(X_train),

    "validation_anomalies": len(X_val),

    "features": len(feature_names),

    "standalone_accuracy":
        accuracy_score(y_val, pred),

    "standalone_balanced_accuracy":
        balanced_accuracy_score(y_val, pred),

    "standalone_macro_f1":
        f1_score(y_val, pred, average="macro"),

    "confidence_threshold":
        confidence_threshold,

    "confidence_threshold_status":
        threshold_status,

    "integrated_evaluations":
        len(integrated),

    "probability_calibration_performed": False,

    "validation_used_for_model_selection": True,

    "test_data_used": False,

    "runtime_seconds":
        time.perf_counter() - START
}

with open(
    OUT / "classification_summary.json", "w"
) as f:

    json.dump(summary, f, indent=2)

print("\n========== FINAL CLASSIFICATION SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("\nResults saved:", OUT)

print("\nPHASE_12A_CLASSIFICATION_COMPLETED")

print("Original datasets unchanged.")
print("Detector weights unchanged.")
print("Independent test data untouched.")
