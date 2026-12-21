
"""
Phase 11B.4
Adaptive threshold optimization.

Fixed vs cumulative vs rolling calibration.
Frozen model weights.
Historical labelled calibration only.
Temporal overlap purging.
Exploratory validation evaluation.
Test data untouched.
"""

from pathlib import Path
import json
import math
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

SOURCE = R / "phase11b" / "training_optimization"

OUT = R / "phase11b" / "adaptive_optimization"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = 0.80
N_BLOCKS = 10
INITIAL_BLOCKS = 4

MIN_CLASS_SAMPLES = 20

START_TIME = time.perf_counter()

CLASS_NAMES = {
    0: "Normal",
    1: "Operational anomaly",
    2: "Telemetry manipulation",
    3: "Replay attack"
}

print("\n========== PHASE 11B.4 ==========")


# ==================================================
# 2. LOAD SELECTED VALIDATION SCORES
# ==================================================

df = pd.read_csv(
    SOURCE / "selected_validation_scores.csv",
    dtype={"event_id": "string"},
    float_precision="round_trip",
    low_memory=False
)

with open(
    SOURCE / "patchad_optimization_summary.json"
) as f:

    source_summary = json.load(f)

assert len(df) == 18856

assert source_summary["test_data_used"] is False

assert df["label"].value_counts().to_dict() == {
    0: 17868,
    1: 388,
    2: 300,
    3: 300
}

df["start_ns"] = df["start_ns"].astype("int64")
df["end_ns"] = df["end_ns"].astype("int64")

assert (
    df["end_ns"] >= df["start_ns"]
).all()

df = df.sort_values([
    "end_ns",
    "label",
    "class_row"
]).reset_index(drop=True)

df["binary_label"] = (
    df["label"] != 0
).astype(int)

configurations = [
    {
        "name": "DL_pooled",
        "column": "best_dl_pooled",
        "constraint": "pooled"
    },
    {
        "name": "DL_classwise",
        "column": "best_dl_classwise",
        "constraint": "classwise"
    },
    {
        "name": "Hybrid_pooled",
        "column": "best_hybrid_pooled",
        "constraint": "pooled"
    },
    {
        "name": "Hybrid_classwise",
        "column": "best_hybrid_classwise",
        "constraint": "classwise"
    }
]

for cfg in configurations:

    column = cfg["column"]

    assert column in df.columns

    assert np.isfinite(
        df[column].to_numpy()
    ).all()

    cfg["model"] = source_summary[column]["model"]

    cfg["method"] = source_summary[column]["method"]

    print(
        cfg["name"],
        "|",
        cfg["model"],
        "|",
        cfg["method"]
    )


# ==================================================
# 3. CREATE CHRONOLOGICAL BLOCKS
# ==================================================

normal_end = df.loc[
    df["label"] == 0,
    "end_ns"
].to_numpy()

normal_end = np.sort(normal_end)

normal_chunks = np.array_split(
    normal_end,
    N_BLOCKS
)

boundaries = np.array([
    chunk[-1]
    for chunk in normal_chunks[:-1]
], dtype=np.int64)

df["block"] = np.searchsorted(
    boundaries,
    df["end_ns"].to_numpy(),
    side="left"
) + 1

block_counts = pd.crosstab(
    df["block"],
    df["label"]
).reindex(
    columns=[0, 1, 2, 3],
    fill_value=0
)

block_counts.columns = [
    "normal",
    "operational",
    "manipulation",
    "replay"
]

print("\n========== BLOCK DISTRIBUTION ==========")

print(block_counts.to_string())

block_counts.to_csv(
    OUT / "chronological_block_distribution.csv"
)


# ==================================================
# 4. HISTORICAL LABEL AVAILABILITY
# ==================================================

# Assumption:
# Normal and simulated attack labels become available
# after the corresponding window ends.
#
# Operational anomaly labels become available after
# the final retained window of their annotated event.
#
# This is an offline retrospective approximation.

df["available_ns"] = df["end_ns"].copy()

op_mask = df["label"] == 1

assert df.loc[
    op_mask,
    "event_id"
].notna().all()

event_end = df.loc[
    op_mask
].groupby(
    "event_id"
)["end_ns"].transform("max")

df.loc[
    op_mask,
    "available_ns"
] = event_end.to_numpy()

assert (
    df["available_ns"] >= df["end_ns"]
).all()


# ==================================================
# 5. PURGED HISTORICAL CALIBRATION
# ==================================================

def get_history(
    current_block,
    rolling=None
):

    current = df[
        df["block"] == current_block
    ]

    assert len(current) > 0

    earliest_start = int(
        current["start_ns"].min()
    )

    previous_boundary = int(
        boundaries[current_block - 2]
    )

    history = df[
        (df["block"] < current_block) &
        (df["available_ns"] <= previous_boundary) &
        (df["available_ns"] < earliest_start)
    ].copy()

    if rolling is not None:

        first_block = max(
            1,
            current_block - rolling
        )

        history = history[
            history["block"] >= first_block
        ].copy()

    if len(history):

        assert history["block"].max() < current_block

        assert (
            history["available_ns"].max()
            < earliest_start
        )

    return history


first_eval_block = INITIAL_BLOCKS + 1

initial_history = get_history(
    first_eval_block
)

evaluation = df[
    df["block"] >= first_eval_block
].copy()

print("\n========== CALIBRATION ==========")

print("Initial calibration:", len(initial_history))

print(
    initial_history["label"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("Evaluation windows:", len(evaluation))

print(
    evaluation["label"]
    .value_counts()
    .sort_index()
    .to_string()
)

assert set(
    initial_history["label"].unique()
) == {0, 1, 2, 3}


# ==================================================
# 6. THRESHOLD CALIBRATION FUNCTIONS
# ==================================================

def recall_threshold(scores, target):

    scores = np.sort(
        np.asarray(scores, dtype=np.float64)
    )[::-1]

    assert len(scores) > 0

    k = math.ceil(
        target * len(scores)
    )

    return float(
        scores[k - 1]
    )


def enough_history(
    history,
    constraint
):

    counts = history["label"].value_counts()

    if counts.get(0, 0) < 100:

        return False

    if constraint == "pooled":

        return (
            (history["label"] != 0).sum()
            >= MIN_CLASS_SAMPLES
        )

    return all(
        counts.get(c, 0) >= MIN_CLASS_SAMPLES
        for c in [1, 2, 3]
    )


def calibrate(
    history,
    column,
    constraint
):

    assert enough_history(
        history,
        constraint
    )

    if constraint == "pooled":

        threshold = recall_threshold(
            history.loc[
                history["label"] != 0,
                column
            ],
            TARGET
        )

    else:

        threshold = min(
            recall_threshold(
                history.loc[
                    history["label"] == c,
                    column
                ],
                TARGET
            )
            for c in [1, 2, 3]
        )

    predictions = (
        history[column].to_numpy()
        >= threshold
    ).astype(int)

    labels = history["label"].to_numpy()

    recall = predictions[
        labels != 0
    ].mean()

    assert recall >= TARGET

    if constraint == "classwise":

        for c in [1, 2, 3]:

            assert predictions[
                labels == c
            ].mean() >= TARGET

    return threshold


# ==================================================
# 7. METRIC FUNCTIONS
# ==================================================

def safe_recall(labels, predictions, c):

    mask = labels == c

    if not mask.any():

        return np.nan

    return float(
        predictions[mask].mean()
    )


def metrics(labels, predictions):

    labels = np.asarray(labels)

    predictions = np.asarray(predictions)

    binary = (
        labels != 0
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        binary,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "samples": len(labels),
        "normal_windows": int((labels == 0).sum()),
        "anomaly_windows": int((labels != 0).sum()),

        "precision": precision_score(
            binary,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            binary,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            binary,
            predictions,
            zero_division=0
        ),

        "fpr": float(
            fp / (fp + tn)
        ) if fp + tn else np.nan,

        "operational_recall": safe_recall(
            labels,
            predictions,
            1
        ),

        "manipulation_recall": safe_recall(
            labels,
            predictions,
            2
        ),

        "replay_recall": safe_recall(
            labels,
            predictions,
            3
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ==================================================
# 8. ADAPTIVE POLICIES
# ==================================================

policies = [
    {
        "name": "fixed",
        "rolling": None
    },
    {
        "name": "cumulative",
        "rolling": None
    },
    {
        "name": "rolling_2",
        "rolling": 2
    },
    {
        "name": "rolling_3",
        "rolling": 3
    },
    {
        "name": "rolling_4",
        "rolling": 4
    },
    {
        "name": "rolling_5",
        "rolling": 5
    }
]

overall_results = []
block_results = []
prediction_results = []


# ==================================================
# 9. RUN ALL ADAPTIVE EXPERIMENTS
# ==================================================

for cfg in configurations:

    name = cfg["name"]
    column = cfg["column"]
    constraint = cfg["constraint"]

    print(
        f"\n========== {name} =========="
    )

    fixed_threshold = calibrate(
        initial_history,
        column,
        constraint
    )

    print(
        "Initial fixed threshold:",
        fixed_threshold
    )

    for policy in policies:

        policy_name = policy["name"]

        policy_predictions = []

        previous_threshold = fixed_threshold

        for block in range(
            first_eval_block,
            N_BLOCKS + 1
        ):

            current = df[
                df["block"] == block
            ].copy()

            fallback = "none"

            if (
                policy_name == "fixed"
                or block == first_eval_block
            ):

                history = initial_history

                threshold = fixed_threshold

            else:

                history = get_history(
                    block,
                    rolling=policy["rolling"]
                )

                # Rolling histories may lack
                # sufficient operational anomalies.
                # Fall back to cumulative history.

                if not enough_history(
                    history,
                    constraint
                ):

                    history = get_history(block)

                    fallback = "cumulative"

                if enough_history(
                    history,
                    constraint
                ):

                    threshold = calibrate(
                        history,
                        column,
                        constraint
                    )

                else:

                    threshold = previous_threshold

                    fallback = "previous_threshold"

            previous_threshold = threshold

            current["prediction"] = (
                current[column].to_numpy()
                >= threshold
            ).astype(int)

            current["threshold"] = threshold

            current["configuration"] = name
            current["policy"] = policy_name

            current["anomaly_score"] = current[column]

            policy_predictions.append(current)

            row = metrics(
                current["label"],
                current["prediction"]
            )

            counts = history["label"].value_counts()

            row.update({
                "configuration": name,
                "model": cfg["model"],
                "method": cfg["method"],
                "constraint": constraint,
                "policy": policy_name,
                "block": block,
                "threshold": threshold,
                "calibration_samples": len(history),
                "calibration_normal": int(counts.get(0, 0)),
                "calibration_operational": int(counts.get(1, 0)),
                "calibration_manipulation": int(counts.get(2, 0)),
                "calibration_replay": int(counts.get(3, 0)),
                "fallback": fallback
            })

            block_results.append(row)

        combined = pd.concat(
            policy_predictions,
            ignore_index=True
        )

        assert len(combined) == len(evaluation)

        assert np.array_equal(
            combined["label"].to_numpy(),
            evaluation["label"].to_numpy()
        )

        row = metrics(
            combined["label"],
            combined["prediction"]
        )

        row.update({
            "configuration": name,
            "model": cfg["model"],
            "method": cfg["method"],
            "constraint": constraint,
            "policy": policy_name
        })

        if constraint == "pooled":

            row["recall_target_met"] = bool(
                row["recall"] >= TARGET
            )

        else:

            row["recall_target_met"] = bool(
                min(
                    row["operational_recall"],
                    row["manipulation_recall"],
                    row["replay_recall"]
                ) >= TARGET
            )

        overall_results.append(row)

        prediction_results.append(
            combined[[
                "configuration",
                "policy",
                "block",
                "class_row",
                "label",
                "class_name",
                "event_id",
                "start_ns",
                "end_ns",
                "anomaly_score",
                "threshold",
                "prediction"
            ]]
        )

        print(
            f"{policy_name:14s} "
            f"| FPR={row['fpr']:.4f} "
            f"| Recall={row['recall']:.4f} "
            f"| F1={row['f1']:.4f} "
            f"| Target met={row['recall_target_met']}"
        )


# ==================================================
# 10. SAVE COMPLETE RESULTS
# ==================================================

overall = pd.DataFrame(
    overall_results
)

blocks = pd.DataFrame(
    block_results
)

predictions = pd.concat(
    prediction_results,
    ignore_index=True
)

assert len(overall) == 24

assert len(blocks) == (
    24 * (N_BLOCKS - INITIAL_BLOCKS)
)

overall.to_csv(
    OUT / "overall_policy_comparison.csv",
    index=False
)

blocks.to_csv(
    OUT / "blockwise_policy_comparison.csv",
    index=False
)

predictions.to_csv(
    OUT / "chronological_predictions.csv",
    index=False
)


# ==================================================
# 11. COMPARE ADAPTIVE VS FIXED
# ==================================================

comparison_rows = []

for cfg in configurations:

    name = cfg["name"]

    subset = overall[
        overall["configuration"] == name
    ]

    fixed = subset[
        subset["policy"] == "fixed"
    ].iloc[0]

    for _, row in subset.iterrows():

        result = row.to_dict()

        result["fixed_fpr"] = float(
            fixed["fpr"]
        )

        result["fixed_recall"] = float(
            fixed["recall"]
        )

        result["fixed_f1"] = float(
            fixed["f1"]
        )

        result["fpr_reduction_pp"] = float(
            100 * (fixed["fpr"] - row["fpr"])
        )

        result["relative_fpr_reduction_pct"] = (
            float(
                100 *
                (fixed["fpr"] - row["fpr"]) /
                fixed["fpr"]
            )
            if fixed["fpr"] > 0
            else np.nan
        )

        result["recall_change_pp"] = float(
            100 * (row["recall"] - fixed["recall"])
        )

        result["operational_recall_change_pp"] = float(
            100 * (
                row["operational_recall"] -
                fixed["operational_recall"]
            )
        )

        result["false_positives_removed"] = int(
            fixed["fp"] - row["fp"]
        )

        result["additional_false_negatives"] = int(
            row["fn"] - fixed["fn"]
        )

        result["improves_fpr_without_recall_loss"] = bool(
            row["fpr"] < fixed["fpr"]
            and row["recall"] >= fixed["recall"]
        )

        result["improves_fpr_without_classwise_loss"] = bool(
            row["fpr"] < fixed["fpr"]
            and all(
                row[c] >= fixed[c]
                for c in [
                    "operational_recall",
                    "manipulation_recall",
                    "replay_recall"
                ]
            )
        )

        comparison_rows.append(result)

comparison = pd.DataFrame(
    comparison_rows
)

comparison.to_csv(
    OUT / "fixed_vs_adaptive_improvements.csv",
    index=False
)


# ==================================================
# 12. SELECT EXPLORATORY WINNERS
# ==================================================

selected = []

for cfg in configurations:

    name = cfg["name"]

    subset = comparison[
        comparison["configuration"] == name
    ].copy()

    eligible = subset[
        subset["recall_target_met"]
    ]

    if len(eligible):

        best = eligible.sort_values(
            ["fpr", "f1"],
            ascending=[True, False]
        ).iloc[0].to_dict()

        best["selection_status"] = (
            "recall_constraint_satisfied"
        )

    else:

        # No successful configuration:
        # retain fixed as reference rather than
        # claiming that a failed policy is optimal.

        best = subset[
            subset["policy"] == "fixed"
        ].iloc[0].to_dict()

        best["selection_status"] = (
            "no_policy_met_recall_constraint"
        )

    selected.append(best)

selected = pd.DataFrame(selected)

selected.to_csv(
    OUT / "selected_policy_comparison.csv",
    index=False
)

print("\n========== BEST POLICIES ==========")

cols = [
    "configuration",
    "policy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "operational_recall",
    "manipulation_recall",
    "replay_recall",
    "fpr_reduction_pp",
    "recall_change_pp",
    "selection_status"
]

print(
    selected[cols].to_string(
        index=False
    )
)


# ==================================================
# 13. OPERATIONAL EVENT COVERAGE
# ==================================================

# This measures retained-event coverage only.
# It is not ESA benchmark event-wise scoring
# and not continuous event detection latency.

event_rows = []

for (cfg, policy), group in predictions.groupby([
    "configuration",
    "policy"
]):

    op = group[
        group["label"] == 1
    ]

    detected = op.groupby(
        "event_id"
    )["prediction"].max()

    event_rows.append({
        "configuration": cfg,
        "policy": policy,
        "retained_events": len(detected),
        "detected_events": int(detected.sum()),
        "missed_events": int(
            len(detected) - detected.sum()
        ),
        "retained_event_coverage": float(
            detected.mean()
        )
    })

event_results = pd.DataFrame(
    event_rows
)

event_results.to_csv(
    OUT / "operational_event_coverage.csv",
    index=False
)


# ==================================================
# 14. THRESHOLD AND FPR GRAPHS
# ==================================================

for _, choice in selected.iterrows():

    name = choice["configuration"]
    chosen_policy = choice["policy"]

    fixed = blocks[
        (blocks["configuration"] == name) &
        (blocks["policy"] == "fixed")
    ].sort_values("block")

    adaptive = blocks[
        (blocks["configuration"] == name) &
        (blocks["policy"] == chosen_policy)
    ].sort_values("block")

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 11),
        sharex=True
    )

    axes[0].plot(
        fixed["block"],
        fixed["threshold"],
        "o--",
        label="Fixed"
    )

    axes[0].plot(
        adaptive["block"],
        adaptive["threshold"],
        "s-",
        label=chosen_policy
    )

    axes[0].set_ylabel(
        "Threshold"
    )

    axes[0].set_title(
        f"{name}: Fixed vs Selected Policy"
    )

    axes[1].plot(
        fixed["block"],
        fixed["fpr"] * 100,
        "o--",
        label="Fixed"
    )

    axes[1].plot(
        adaptive["block"],
        adaptive["fpr"] * 100,
        "s-",
        label=chosen_policy
    )

    axes[1].set_ylabel(
        "False positive rate (%)"
    )

    axes[2].plot(
        fixed["block"],
        fixed["recall"] * 100,
        "o--",
        label="Fixed"
    )

    axes[2].plot(
        adaptive["block"],
        adaptive["recall"] * 100,
        "s-",
        label=chosen_policy
    )

    axes[2].axhline(
        TARGET * 100,
        color="red",
        linestyle=":",
        label="Recall target"
    )

    axes[2].set_ylabel(
        "Pooled recall (%)"
    )

    axes[2].set_xlabel(
        "Chronological evaluation block"
    )

    for ax in axes:

        ax.grid(alpha=0.2)
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        OUT / f"{name}_threshold_fpr_recall.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 15. ALL POLICY COMPARISON GRAPHS
# ==================================================

policy_order = [
    p["name"]
    for p in policies
]

for metric, title, filename in [
    (
        "fpr",
        "False Positive Rate Across Threshold Policies",
        "01_all_policy_fpr.png"
    ),
    (
        "recall",
        "Recall Across Threshold Policies",
        "02_all_policy_recall.png"
    ),
    (
        "f1",
        "F1-score Across Threshold Policies",
        "03_all_policy_f1.png"
    )
]:

    pivot = overall.pivot(
        index="configuration",
        columns="policy",
        values=metric
    ).reindex(
        columns=policy_order
    )

    ax = pivot.mul(100).plot(
        kind="bar",
        figsize=(14, 7),
        rot=15
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)

    if metric == "recall":

        ax.axhline(
            80,
            color="red",
            linestyle="--"
        )

    plt.tight_layout()

    plt.savefig(
        OUT / filename,
        dpi=300
    )

    plt.close()


# ==================================================
# 16. RECALL-FPR TRADEOFF GRAPH
# ==================================================

fig, ax = plt.subplots(
    figsize=(11, 7)
)

for name, group in overall.groupby(
    "configuration"
):

    ax.scatter(
        group["fpr"] * 100,
        group["recall"] * 100,
        s=75,
        label=name
    )

    fixed = group[
        group["policy"] == "fixed"
    ].iloc[0]

    ax.annotate(
        f"{name} fixed",
        (
            fixed["fpr"] * 100,
            fixed["recall"] * 100
        ),
        fontsize=8,
        xytext=(4, 4),
        textcoords="offset points"
    )

ax.axhline(
    80,
    color="red",
    linestyle="--"
)

ax.set_xlabel(
    "False positive rate (%)"
)

ax.set_ylabel(
    "Pooled recall (%)"
)

ax.set_title(
    "Recall–False Alarm Tradeoff"
)

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "04_recall_fpr_tradeoff.png",
    dpi=300
)

plt.close()


# ==================================================
# 17. FINAL SUMMARY
# ==================================================

summary = {
    "phase": "11B.4",
    "configurations": configurations,
    "policies_evaluated": len(overall),
    "chronological_blocks": N_BLOCKS,
    "initial_calibration_blocks": INITIAL_BLOCKS,
    "initial_calibration_samples": len(initial_history),
    "evaluation_samples": len(evaluation),
    "target_recall": TARGET,
    "minimum_class_calibration_samples": MIN_CLASS_SAMPLES,
    "model_weights_changed": False,
    "test_data_used": False,
    "evaluation_type": "exploratory_validation",
    "full_validation_model_selection": True,
    "historical_label_availability_assumed": True,
    "exact_patchad_reproduction": False,
    "selected_policies": json.loads(
        selected.to_json(
            orient="records"
        )
    ),
    "runtime_seconds": (
        time.perf_counter() - START_TIME
    )
}

with open(
    OUT / "adaptive_optimization_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\n========== ADAPTIVE OPTIMIZATION SUMMARY ==========")

print(
    json.dumps(
        summary,
        indent=2
    )
)

print("\nResults saved:", OUT)

print("\nPHASE_11B4_ADAPTIVE_OPTIMIZATION_COMPLETED")

print("Model weights unchanged.")
print("Original datasets unchanged.")
print("Test data untouched.")
