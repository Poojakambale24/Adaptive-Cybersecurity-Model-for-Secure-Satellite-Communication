
"""
Phase 11B.4
PatchAD-inspired adaptive threshold optimization.

Reuse the existing independently implemented
adaptive threshold protocol for fair comparison.

Original DTAAD script and results preserved.
No retraining.
No test data access.
"""

from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

SOURCE = (
    R / "phase11b" / "training_optimization"
)

OUT = (
    R / "phase11b" / "adaptive_optimization"
)

COMPARE = (
    R / "phase11_comparative_evaluation"
)

DTAAD = (
    R / "phase11a" / "adaptive_optimization"
)

OUT.mkdir(parents=True, exist_ok=True)
COMPARE.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("\n========== PHASE 11B.4 ==========")


# ==================================================
# 2. VERIFY EXISTING RESULTS
# ==================================================

required_files = [
    ROOT / "11A7_dtaad_adaptive_optimization.py",

    SOURCE / "selected_validation_scores.csv",

    SOURCE / "patchad_optimization_summary.json",

    DTAAD / "overall_policy_comparison.csv",

    DTAAD / "selected_policy_comparison.csv",

    DTAAD / "chronological_predictions.csv"
]

for path in required_files:

    assert path.is_file(), (
        f"Missing required file: {path}"
    )

with open(
    SOURCE / "patchad_optimization_summary.json"
) as f:

    summary = json.load(f)

assert summary["test_data_used"] is False

assert summary["models_trained"] == 6

assert summary["validation_windows"] == 18856

assert summary["training_normal_windows"] == 18947

print("Previous training results: VERIFIED")


# ==================================================
# 3. VERIFY SCORE ALIGNMENT
# ==================================================

patch_scores = pd.read_csv(
    SOURCE / "selected_validation_scores.csv",
    dtype={"event_id": "string"},
    low_memory=False
)

dtaad_scores = pd.read_csv(
    R / "phase11a"
    / "advanced_optimization"
    / "selected_validation_scores.csv",
    dtype={"event_id": "string"},
    low_memory=False
)

assert len(patch_scores) == 18856
assert len(dtaad_scores) == 18856

for col in [
    "label",
    "class_row",
    "start_ns",
    "end_ns"
]:

    assert np.array_equal(
        patch_scores[col].to_numpy(),
        dtaad_scores[col].to_numpy()
    ), f"Alignment failed: {col}"

assert patch_scores["event_id"].fillna("").equals(
    dtaad_scores["event_id"].fillna("")
)

score_columns = [
    "best_dl_pooled",
    "best_dl_classwise",
    "best_hybrid_pooled",
    "best_hybrid_classwise"
]

for col in score_columns:

    assert col in patch_scores.columns

    assert np.isfinite(
        patch_scores[col].to_numpy()
    ).all()

    print(
        col,
        "|",
        summary[col]["model"],
        "|",
        summary[col]["method"]
    )

print("Cross-model score alignment: PASSED")


# ==================================================
# 4. REUSE IDENTICAL ADAPTIVE PROTOCOL
# ==================================================

original_script = (
    ROOT / "11A7_dtaad_adaptive_optimization.py"
)

original_text = original_script.read_text(
    encoding="utf-8-sig"
)

adapted = original_text

replacements = [
    (
        'R / "phase11a" / "advanced_optimization"',
        'R / "phase11b" / "training_optimization"'
    ),
    (
        'R / "phase11a" / "adaptive_optimization"',
        'R / "phase11b" / "adaptive_optimization"'
    ),
    (
        "advanced_optimization_summary.json",
        "patchad_optimization_summary.json"
    ),
    (
        "11A.7",
        "11B.4"
    ),
    (
        "PHASE_11A7_ADAPTIVE_OPTIMIZATION_COMPLETED",
        "PHASE_11B4_ADAPTIVE_OPTIMIZATION_COMPLETED"
    ),
    (
        '"exact_dtaad_reproduction"',
        '"exact_patchad_reproduction"'
    )
]

for old, new in replacements:

    assert old in adapted, (
        f"Expected source pattern not found: {old}"
    )

    adapted = adapted.replace(old, new)

assert 'R / "phase11a"' not in adapted

generated_script = (
    ROOT / "11B4_patchad_adaptive_engine.py"
)

# Check syntax before execution.

compile(
    adapted,
    str(generated_script),
    "exec"
)

generated_script.write_text(
    adapted,
    encoding="utf-8"
)

print("\nAdaptive engine generated.")

print("Original DTAAD script unchanged.")

print("\n========== RUNNING ADAPTIVE ENGINE ==========")

subprocess.run(
    [
        sys.executable,
        "-u",
        str(generated_script)
    ],
    cwd=ROOT,
    check=True
)

assert original_script.read_text(
    encoding="utf-8-sig"
) == original_text


# ==================================================
# 5. LOAD ADAPTIVE RESULTS
# ==================================================

patch_all = pd.read_csv(
    OUT / "overall_policy_comparison.csv"
)

dtaad_all = pd.read_csv(
    DTAAD / "overall_policy_comparison.csv"
)

patch_selected = pd.read_csv(
    OUT / "selected_policy_comparison.csv"
)

dtaad_selected = pd.read_csv(
    DTAAD / "selected_policy_comparison.csv"
)

assert len(patch_all) == 24
assert len(dtaad_all) == 24

assert len(patch_selected) == 4
assert len(dtaad_selected) == 4

with open(
    OUT / "adaptive_optimization_summary.json"
) as f:

    patch_adaptive_summary = json.load(f)

with open(
    DTAAD / "adaptive_optimization_summary.json"
) as f:

    dtaad_adaptive_summary = json.load(f)

for key in [
    "chronological_blocks",
    "initial_calibration_blocks",
    "initial_calibration_samples",
    "evaluation_samples",
    "target_recall",
    "minimum_class_calibration_samples"
]:

    assert (
        patch_adaptive_summary[key]
        == dtaad_adaptive_summary[key]
    ), f"Protocol mismatch: {key}"

assert patch_adaptive_summary[
    "test_data_used"
] is False

assert dtaad_adaptive_summary[
    "test_data_used"
] is False


# ==================================================
# 6. VERIFY IDENTICAL EVALUATION WINDOWS
# ==================================================

patch_predictions = pd.read_csv(
    OUT / "chronological_predictions.csv",
    dtype={"event_id": "string"},
    low_memory=False
)

dtaad_predictions = pd.read_csv(
    DTAAD / "chronological_predictions.csv",
    dtype={"event_id": "string"},
    low_memory=False
)

keys = [
    "configuration",
    "policy",
    "block",
    "label",
    "class_row",
    "start_ns",
    "end_ns"
]

pa = patch_predictions.sort_values(
    keys
)[keys].reset_index(drop=True)

da = dtaad_predictions.sort_values(
    keys
)[keys].reset_index(drop=True)

assert pa.equals(da), (
    "Evaluation window alignment failed"
)

print("\nIdentical evaluation windows: PASSED")
print("Identical calibration protocol: PASSED")


# ==================================================
# 7. COMPLETE CROSS-MODEL COMPARISON
# ==================================================

patch_all["family"] = "PatchAD-inspired"

dtaad_all["family"] = "DTAAD-inspired"

all_comparison = pd.concat(
    [dtaad_all, patch_all],
    ignore_index=True
)

all_comparison.to_csv(
    COMPARE / "all_adaptive_policy_comparison.csv",
    index=False
)

patch_selected["family"] = "PatchAD-inspired"

dtaad_selected["family"] = "DTAAD-inspired"

selected = pd.concat(
    [dtaad_selected, patch_selected],
    ignore_index=True
)

selected.to_csv(
    COMPARE / "selected_adaptive_comparison.csv",
    index=False
)

cols = [
    "family",
    "configuration",
    "policy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "operational_recall",
    "manipulation_recall",
    "replay_recall",
    "recall_target_met"
]

print("\n========== SELECTED MODEL COMPARISON ==========")

print(
    selected[cols].to_string(index=False)
)


# ==================================================
# 8. IDENTIFY ELIGIBLE ADAPTIVE POLICIES
# ==================================================

eligible = all_comparison[
    (all_comparison["policy"] != "fixed")
    &
    (all_comparison["recall_target_met"] == True)
].copy()

eligible = eligible.sort_values(
    ["fpr", "f1"],
    ascending=[True, False]
)

eligible.to_csv(
    COMPARE / "eligible_adaptive_policies.csv",
    index=False
)

balanced = eligible[
    eligible["configuration"].str.endswith(
        "classwise"
    )
].copy()

balanced.to_csv(
    COMPARE / "eligible_balanced_adaptive_policies.csv",
    index=False
)

print("\n========== BALANCED ADAPTIVE POLICIES ==========")

if len(balanced):

    print(
        balanced[cols].head(10).to_string(
            index=False
        )
    )

else:

    print(
        "No adaptive policy satisfied "
        "all three classwise recall constraints."
    )


# ==================================================
# 9. FIXED VS ADAPTIVE IMPROVEMENT
# ==================================================

improvement_rows = []

for (family, configuration), group in (
    all_comparison.groupby(
        ["family", "configuration"]
    )
):

    fixed = group[
        group["policy"] == "fixed"
    ].iloc[0]

    for _, row in group.iterrows():

        if row["policy"] == "fixed":
            continue

        result = row.to_dict()

        result["fixed_fpr"] = fixed["fpr"]
        result["fixed_recall"] = fixed["recall"]
        result["fixed_f1"] = fixed["f1"]

        result["fpr_reduction_pp"] = (
            100 * (fixed["fpr"] - row["fpr"])
        )

        result["recall_change_pp"] = (
            100 * (row["recall"] - fixed["recall"])
        )

        result["false_positives_removed"] = (
            fixed["fp"] - row["fp"]
        )

        result["additional_false_negatives"] = (
            row["fn"] - fixed["fn"]
        )

        result["improves_without_recall_loss"] = (
            row["fpr"] < fixed["fpr"]
            and row["recall"] >= fixed["recall"]
        )

        result["improves_without_classwise_loss"] = (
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

        improvement_rows.append(result)

improvements = pd.DataFrame(
    improvement_rows
)

improvements.to_csv(
    COMPARE / "adaptive_improvement_analysis.csv",
    index=False
)

print("\n========== ADAPTIVE IMPROVEMENTS ==========")

print(
    improvements[
        improvements["recall_target_met"] == True
    ][[
        "family",
        "configuration",
        "policy",
        "fixed_fpr",
        "fpr",
        "fixed_recall",
        "recall",
        "fpr_reduction_pp",
        "false_positives_removed",
        "additional_false_negatives"
    ]].sort_values(
        "fpr_reduction_pp",
        ascending=False
    ).head(12).to_string(index=False)
)


# ==================================================
# 10. FULL VALIDATION FIXED COMPARISON
# ==================================================

full_fixed = pd.read_csv(
    SOURCE / "preliminary_cross_model_comparison.csv"
)

full_fixed.to_csv(
    COMPARE / "full_validation_fixed_comparison.csv",
    index=False
)

# Keep full-validation results separate from
# chronological adaptive evaluation results.


# ==================================================
# 11. PLOT FULL VALIDATION PERFORMANCE
# ==================================================

for suffix, selection in [
    ("pooled", "best_dl_pooled"),
    ("classwise", "best_dl_classwise")
]:

    subset = full_fixed[
        full_fixed["selection"] == selection
    ].set_index("family")

    ax = subset[[
        "precision",
        "recall",
        "f1",
        "fpr"
    ]].mul(100).T.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        f"Full Validation: {suffix.title()} "
        "Recall Constraint"
    )

    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.2)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=9
        )

    plt.tight_layout()

    plt.savefig(
        COMPARE / f"01_fixed_{suffix}.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 12. PLOT SELECTED ADAPTIVE COMPARISON
# ==================================================

for metric in [
    "fpr",
    "recall",
    "f1"
]:

    pivot = selected.pivot(
        index="configuration",
        columns="family",
        values=metric
    )

    ax = pivot.mul(100).plot(
        kind="bar",
        figsize=(12, 6),
        rot=15
    )

    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        f"Selected Threshold Policies: "
        f"{metric.upper()}"
    )

    ax.grid(axis="y", alpha=0.2)

    if metric == "recall":

        ax.axhline(
            80,
            linestyle="--",
            color="red"
        )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=9
        )

    plt.tight_layout()

    plt.savefig(
        COMPARE / f"02_selected_{metric}.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 13. CLASSWISE DETECTION COMPARISON
# ==================================================

classwise = selected[
    selected["configuration"] == "DL_classwise"
].copy()

classwise["display"] = (
    classwise["family"]
    + " / "
    + classwise["policy"]
)

ax = classwise.set_index("display")[[
    "operational_recall",
    "manipulation_recall",
    "replay_recall"
]].mul(100).T.plot(
    kind="bar",
    figsize=(11, 7),
    rot=10
)

ax.axhline(
    80,
    color="red",
    linestyle="--",
    label="80% target"
)

ax.set_ylabel("Recall (%)")
ax.set_ylim(0, 110)

ax.set_title(
    "Classwise Recall: Selected Pure DL Policies"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    COMPARE / "03_classwise_detection.png",
    dpi=300
)

plt.close()


# ==================================================
# 14. COMPUTATIONAL PROFILING COMPARISON
# ==================================================

training = pd.read_csv(
    SOURCE / "training_comparison.csv"
)

training.to_csv(
    COMPARE / "patchad_training_profile.csv",
    index=False
)

profile_cols = [
    "name",
    "parameters",
    "training_seconds",
    "peak_gpu_memory_mib",
    "model_size_bytes",
    "amortized_ms_per_window",
    "windows_per_second"
]

print("\n========== PATCHAD COMPUTATIONAL PROFILE ==========")

print(
    training[profile_cols].to_string(
        index=False
    )
)


# ==================================================
# 15. FINAL SUMMARY
# ==================================================

final = {
    "phase": "11B.4",

    "patchad_adaptive_experiments": len(patch_all),

    "cross_model_policy_comparisons": len(
        all_comparison
    ),

    "identical_evaluation_windows": True,

    "identical_calibration_protocol": True,

    "model_weights_changed": False,

    "test_data_used": False,

    "evaluation_type": (
        "exploratory chronological validation"
    ),

    "full_validation_model_selection": True,

    "historical_label_availability_assumed": True,

    "eligible_adaptive_policies": len(eligible),

    "eligible_balanced_adaptive_policies": len(
        balanced
    ),

    "patchad_selected_policies": json.loads(
        patch_selected.to_json(
            orient="records"
        )
    ),

    "best_balanced_adaptive_policy": (
        json.loads(
            balanced.iloc[0].to_json()
        )
        if len(balanced)
        else None
    ),

    "runtime_seconds": (
        time.perf_counter() - START
    )
}

with open(
    COMPARE / "comparative_summary.json",
    "w"
) as f:

    json.dump(final, f, indent=2)

print("\n========== FINAL COMPARATIVE SUMMARY ==========")

print(json.dumps(final, indent=2))

print("\nAdaptive results:", OUT)

print("Comparative results:", COMPARE)

print(
    "\nPHASE_11B4_COMPARATIVE_EVALUATION_COMPLETED"
)

print("Original datasets unchanged.")
print("Original DTAAD script unchanged.")
print("Model weights unchanged.")
print("Test data untouched.")
