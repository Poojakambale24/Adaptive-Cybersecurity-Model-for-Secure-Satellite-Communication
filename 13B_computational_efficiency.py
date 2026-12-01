
"""
Phase 13B: Computational efficiency analysis.
FINAL CORRECTED VERSION

Consolidates existing measured training and scoring
profiles without retraining or accessing test data.

Validation component extraction measurements:
18,856 windows for both detector families.
"""

from pathlib import Path
import json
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

OUT = R / "phase13b"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

VALIDATION_WINDOWS = 18856

print("\n========== PHASE 13B FINAL ==========")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})


# ==================================================
# 2. LOAD EXISTING COMPUTATIONAL PROFILES
# ==================================================

sources = {
    "DTAAD-inspired":
        R / "phase11a"
        / "advanced_optimization"
        / "training_comparison.csv",

    "PatchAD-inspired":
        R / "phase11b"
        / "training_optimization"
        / "training_comparison.csv"
}

aliases = {
    "name": [
        "name", "configuration",
        "config", "model", "variant"
    ],

    "parameters": [
        "parameters", "trainable_parameters",
        "parameter_count", "num_parameters"
    ],

    "training_seconds": [
        "training_seconds", "train_seconds",
        "training_time_seconds"
    ],

    "peak_gpu_memory_mib": [
        "peak_gpu_memory_mib",
        "peak_memory_mib",
        "peak_cuda_memory_mib"
    ],

    "model_size_bytes": [
        "model_size_bytes",
        "checkpoint_size_bytes"
    ],

    "component_extraction_seconds": [
        "component_extraction_seconds"
    ],

    "amortized_ms_per_window": [
        "amortized_ms_per_window",
        "inference_ms_per_window",
        "scoring_ms_per_window"
    ],

    "windows_per_second": [
        "windows_per_second",
        "throughput_windows_per_second"
    ]
}

tables = []

recovered_count = 0
verified_count = 0

for family, path in sources.items():

    assert path.exists(), f"Missing: {path}"

    raw = pd.read_csv(path)

    print("\nFamily:", family)
    print("Available columns:", raw.columns.tolist())

    rename = {}

    for canonical, options in aliases.items():

        found = next(
            (c for c in options if c in raw.columns),
            None
        )

        if found is not None:
            rename[found] = canonical

    df = raw.rename(columns=rename).copy()

    assert "name" in df.columns
    assert len(df) == 6

    records = []

    for row in df.to_dict("records"):

        name = str(row["name"])

        folder = path.parent / name
        summary_path = folder / "training_summary.json"

        extra = {}

        if summary_path.exists():

            with open(summary_path) as f:
                extra = json.load(f)

        record = {
            "family": family,
            "name": name
        }

        for metric, options in aliases.items():

            if metric == "name":
                continue

            value = row.get(metric, np.nan)

            if pd.isna(value):

                for option in options:

                    candidate = extra.get(option)

                    if isinstance(candidate, (int, float)):
                        value = candidate
                        break

            record[metric] = value

        # Recover exact checkpoint file size
        # if the recorded measurement is missing.

        if pd.isna(record["model_size_bytes"]):

            checkpoint = folder / "model.pt"

            if checkpoint.exists():

                record["model_size_bytes"] = (
                    checkpoint.stat().st_size
                )

        # ==========================================
        # CORRECTED COMPUTATIONAL MEASUREMENTS
        # ==========================================

        extraction_seconds = record[
            "component_extraction_seconds"
        ]

        assert pd.notna(extraction_seconds), (
            f"Missing extraction time: {family} {name}"
        )

        extraction_seconds = float(
            extraction_seconds
        )

        assert np.isfinite(extraction_seconds)
        assert extraction_seconds > 0

        calculated_ms = (
            extraction_seconds * 1000
            / VALIDATION_WINDOWS
        )

        calculated_throughput = (
            VALIDATION_WINDOWS
            / extraction_seconds
        )

        old_ms = record[
            "amortized_ms_per_window"
        ]

        old_throughput = record[
            "windows_per_second"
        ]

        # Verify previously recorded measurements.

        if pd.notna(old_ms):

            assert np.isclose(
                float(old_ms),
                calculated_ms,
                rtol=0.001,
                atol=1e-9
            ), f"Scoring time mismatch: {name}"

        if pd.notna(old_throughput):

            assert np.isclose(
                float(old_throughput),
                calculated_throughput,
                rtol=0.001,
                atol=1e-9
            ), f"Throughput mismatch: {name}"

        if pd.isna(old_ms) or pd.isna(old_throughput):

            recovered_count += 1

            measurement_source = (
                "recovered_from_recorded_extraction_time"
            )

        else:

            verified_count += 1

            measurement_source = (
                "existing_measurements_verified"
            )

        record["amortized_ms_per_window"] = (
            calculated_ms
        )

        record["windows_per_second"] = (
            calculated_throughput
        )

        record["validation_windows"] = (
            VALIDATION_WINDOWS
        )

        record["measurement_source"] = (
            measurement_source
        )

        records.append(record)

        print(
            name,
            "| Scoring:",
            round(calculated_ms, 6),
            "ms/window",
            "| Throughput:",
            round(calculated_throughput, 2),
            "windows/s",
            "|",
            measurement_source
        )

    tables.append(pd.DataFrame(records))

profiles = pd.concat(
    tables,
    ignore_index=True
)

assert len(profiles) == 12

assert not profiles.duplicated(
    ["family", "name"]
).any()

assert recovered_count + verified_count == 12


# ==================================================
# 3. NUMERICAL INTEGRITY CHECKS
# ==================================================

numeric = [
    "parameters",
    "training_seconds",
    "peak_gpu_memory_mib",
    "model_size_bytes",
    "component_extraction_seconds",
    "amortized_ms_per_window",
    "windows_per_second",
    "validation_windows"
]

for col in numeric:

    profiles[col] = pd.to_numeric(
        profiles[col],
        errors="raise"
    )

    assert profiles[col].notna().all(), (
        f"Missing values remain in {col}"
    )

    assert np.isfinite(profiles[col]).all()

    assert (profiles[col] > 0).all()

assert (
    profiles["validation_windows"]
    == VALIDATION_WINDOWS
).all()

expected_throughput = (
    1000 / profiles["amortized_ms_per_window"]
)

relative_error = np.abs(
    expected_throughput
    - profiles["windows_per_second"]
) / expected_throughput

assert (relative_error < 1e-6).all()

profiles["model_size_kib"] = (
    profiles["model_size_bytes"] / 1024
)

profiles["training_minutes"] = (
    profiles["training_seconds"] / 60
)

profiles.to_csv(
    OUT / "all_computational_profiles.csv",
    index=False
)

missing = profiles.isna().sum()

assert int(missing.sum()) == 0

print("\n========== INTEGRITY VERIFICATION ==========")

print("Validation denominator:", VALIDATION_WINDOWS)

print("Recovered configurations:", recovered_count)

print("Verified configurations:", verified_count)

print("Throughput consistency: PASSED")

print("Missing measurements:", int(missing.sum()))

print("\n========== ALL COMPUTATIONAL PROFILES ==========")

print(profiles[[
    "family",
    "name",
    "parameters",
    "training_seconds",
    "peak_gpu_memory_mib",
    "model_size_kib",
    "component_extraction_seconds",
    "amortized_ms_per_window",
    "windows_per_second"
]].to_string(index=False))


# ==================================================
# 4. SELECTED DETECTOR CONFIGURATIONS
# ==================================================

selected = [
    (
        "DTAAD-inspired",
        "V4_H5_MSE",
        "DL_pooled"
    ),
    (
        "DTAAD-inspired",
        "V2_H1_MSE",
        "DL_classwise"
    ),
    (
        "PatchAD-inspired",
        "P5_DENOISING",
        "DL_pooled / DL_classwise"
    )
]

selected_rows = []

for family, name, configuration in selected:

    match = profiles[
        (profiles["family"] == family)
        &
        (profiles["name"] == name)
    ].copy()

    assert len(match) == 1

    match["selected_configuration"] = configuration

    selected_rows.append(match)

main = pd.concat(
    selected_rows,
    ignore_index=True
)

main.to_csv(
    OUT / "selected_detector_efficiency.csv",
    index=False
)

print("\n========== SELECTED DETECTOR EFFICIENCY ==========")

print(main[[
    "family",
    "name",
    "parameters",
    "training_seconds",
    "peak_gpu_memory_mib",
    "model_size_kib",
    "amortized_ms_per_window",
    "windows_per_second",
    "selected_configuration"
]].to_string(index=False))


# ==================================================
# 5. SELECTED MODEL RESOURCE COMPARISON
# ==================================================

dtaad = main[
    main["name"] == "V4_H5_MSE"
].iloc[0]

patchad = main[
    main["name"] == "P5_DENOISING"
].iloc[0]

comparison_rows = []

for metric in [
    "parameters",
    "training_seconds",
    "peak_gpu_memory_mib",
    "model_size_kib",
    "amortized_ms_per_window",
    "windows_per_second"
]:

    d = float(dtaad[metric])
    p = float(patchad[metric])

    comparison_rows.append({
        "metric": metric,
        "DTAAD_pooled": d,
        "PatchAD_pooled": p,
        "PatchAD_to_DTAAD_ratio": p / d,
        "PatchAD_relative_change_percent":
            (p - d) / d * 100
    })

resource_comparison = pd.DataFrame(
    comparison_rows
)

resource_comparison.to_csv(
    OUT / "selected_model_resource_comparison.csv",
    index=False
)

print("\n========== RESOURCE COMPARISON ==========")

print(
    resource_comparison.to_string(index=False)
)


# ==================================================
# 6. FIGURE GENERATION HELPERS
# ==================================================

def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg", "pdf"]:

        fig.savefig(
            OUT / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)


figure_names = []


def metric_plot(
    df,
    metric,
    ylabel,
    title,
    filename,
    decimals=2
):

    assert df[metric].notna().all()

    fig, ax = plt.subplots(
        figsize=(max(8, len(df) * 1.05), 6)
    )

    labels = [
        f"{f.replace('-inspired', '')}\n{n}"
        for f, n in zip(
            df["family"],
            df["name"]
        )
    ]

    colors = [
        "#5470a8" if f == "DTAAD-inspired"
        else "#087f8c"
        for f in df["family"]
    ]

    values = df[metric].to_numpy()

    bars = ax.bar(
        range(len(values)),
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:,.{decimals}f}"
            for v in values
        ],
        padding=3,
        fontsize=9
    )

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=25 if len(labels) > 4 else 0,
        ha="right" if len(labels) > 4 else "center"
    )

    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.set_ylim(
        0,
        max(values) * 1.20
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    save_figure(
        fig,
        filename
    )

    figure_names.append(filename)


# ==================================================
# 7. ALL ARCHITECTURE COMPARISON GRAPHS
# ==================================================

specifications = [
    (
        "parameters",
        "Trainable parameters",
        "Model architecture complexity",
        "01_parameter_comparison",
        0
    ),
    (
        "model_size_kib",
        "Checkpoint size (KiB)",
        "Model storage requirement",
        "02_model_size_comparison",
        2
    ),
    (
        "training_seconds",
        "Training time (seconds)",
        "Recorded model training time",
        "03_training_time_comparison",
        2
    ),
    (
        "peak_gpu_memory_mib",
        "Peak allocated GPU memory (MiB)",
        "Recorded GPU memory requirement",
        "04_gpu_memory_comparison",
        2
    ),
    (
        "amortized_ms_per_window",
        "Amortized scoring time (ms/window)",
        "Validation component extraction time per window",
        "05_scoring_time_comparison",
        3
    ),
    (
        "windows_per_second",
        "Windows per second",
        "Validation component extraction throughput",
        "06_throughput_comparison",
        0
    )
]

for spec in specifications:

    metric_plot(
        profiles,
        *spec
    )


# ==================================================
# 8. SELECTED DETECTOR GRAPHS
# ==================================================

metric_plot(
    main,
    "amortized_ms_per_window",
    "Amortized scoring time (ms/window)",
    "Selected detector computational efficiency",
    "07_selected_detector_scoring_time",
    3
)

metric_plot(
    main,
    "parameters",
    "Trainable parameters",
    "Selected detector architecture complexity",
    "08_selected_detector_parameters",
    0
)


# ==================================================
# 9. PARAMETER-EFFICIENCY TRADE-OFF
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for family, group in profiles.groupby("family"):

    color = (
        "#5470a8"
        if family == "DTAAD-inspired"
        else "#087f8c"
    )

    ax.scatter(
        group["parameters"],
        group["windows_per_second"],
        s=75,
        label=family,
        color=color,
        alpha=0.85
    )

    for i, row in enumerate(
        group.itertuples(index=False)
    ):

        ax.annotate(
            row.name.split("_")[0],
            (
                row.parameters,
                row.windows_per_second
            ),
            xytext=(
                6,
                6 if i % 2 == 0 else -12
            ),
            textcoords="offset points",
            fontsize=9
        )

ax.set_xlabel("Trainable parameters")

ax.set_ylabel("Windows per second")

ax.set_title(
    "Model complexity versus scoring throughput"
)

ax.legend()

ax.grid(alpha=0.2)

save_figure(
    fig,
    "09_complexity_throughput_tradeoff"
)

figure_names.append(
    "09_complexity_throughput_tradeoff"
)


# ==================================================
# 10. FIGURE INDEX FOR REPORT AND PPT
# ==================================================

figure_descriptions = {
    "01_parameter_comparison":
        "Architecture complexity across all 12 models",

    "02_model_size_comparison":
        "Checkpoint storage requirement",

    "03_training_time_comparison":
        "Recorded training cost across configurations",

    "04_gpu_memory_comparison":
        "Recorded peak allocated GPU memory",

    "05_scoring_time_comparison":
        "Batch-amortized validation scoring time",

    "06_throughput_comparison":
        "Validation windows processed per second",

    "07_selected_detector_scoring_time":
        "Selected architecture scoring efficiency",

    "08_selected_detector_parameters":
        "Selected architecture parameter comparison",

    "09_complexity_throughput_tradeoff":
        "Relationship between complexity and throughput"
}

figure_index = []

for name in figure_names:

    figure_index.append({
        "figure": name,
        "description": figure_descriptions[name],
        "evaluation_split": "validation",
        "png": f"{name}.png",
        "svg": f"{name}.svg",
        "pdf": f"{name}.pdf",
        "source_table":
            "selected_detector_efficiency.csv"
            if name.startswith(("07_", "08_"))
            else "all_computational_profiles.csv"
    })

pd.DataFrame(figure_index).to_csv(
    OUT / "figure_index.csv",
    index=False
)


# ==================================================
# 11. FINAL GRAPH AND RESULT AUDIT
# ==================================================

assert len(figure_names) == 9

for name in figure_names:

    for extension in ["png", "svg", "pdf"]:

        path = OUT / f"{name}.{extension}"

        assert path.exists(), (
            f"Missing figure: {path}"
        )

        assert path.stat().st_size > 0

assert int(profiles.isna().sum().sum()) == 0

summary = {
    "phase": "13B",

    "version": "final_corrected",

    "model_configurations": len(profiles),

    "selected_architectures": len(main),

    "validation_windows_per_model":
        VALIDATION_WINDOWS,

    "source":
        "existing measured validation extraction profiles",

    "timing_scope":
        "validation component extraction only",

    "recovered_configurations":
        recovered_count,

    "verified_existing_configurations":
        verified_count,

    "missing_measurements": {},

    "scoring_time_definition":
        "recorded batch-amortized component extraction time per window",

    "scoring_time_formula":
        "extraction_seconds * 1000 / 18856",

    "throughput_formula":
        "18856 / extraction_seconds",

    "throughput_consistency_passed": True,

    "fresh_single_window_benchmark": False,

    "continuous_stream_detection_delay": False,

    "matched_hardware_benchmark_performed": False,

    "models_retrained": False,

    "original_training_results_modified": False,

    "test_data_used": False,

    "graphs_png": len(figure_names),

    "graphs_svg": len(figure_names),

    "graphs_pdf": len(figure_names),

    "figure_index_generated": True,

    "runtime_seconds":
        time.perf_counter() - START
}

with open(
    OUT / "computational_efficiency_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\n========== FINAL EFFICIENCY SUMMARY ==========")

print(
    json.dumps(
        summary,
        indent=2
    )
)

print("\n========== GENERATED FIGURES ==========")

for name in figure_names:

    print(
        name + " [PNG / SVG / PDF]"
    )

print("\n========== FINAL INTEGRITY STATUS ==========")

print("All 12 configurations available: PASSED")

print("Missing computational measurements: ZERO")

print("Scoring time verification: PASSED")

print("Throughput verification: PASSED")

print("Figure file verification: PASSED")

print("Figure index generation: PASSED")

print("\nResults saved:", OUT)

print("\nPHASE_13B_FINAL_EFFICIENCY_ANALYSIS_COMPLETED")

print("Original datasets unchanged.")
print("Original model weights unchanged.")
print("Original training results unchanged.")
print("Independent test data untouched.")
