
"""
Phase 13A: Retained-window event detection latency.

Uses existing chronological validation predictions.
No retraining. No independent test access.
Not a continuous-stream ESA benchmark reproduction.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

OUT = R / "phase13a"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

NS = 1_000_000_000
GRID_SECONDS = 90
WINDOW_STEPS = 20
ATTACK_START_STEP = 12

CHANNELS = [
    "channel_14",
    "channel_21",
    "channel_29"
]

NAMES = {
    1: "Operational",
    2: "Manipulation",
    3: "Replay"
}

COLORS = {
    "fixed": "#64748b",
    "adaptive": "#087f8c"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

print("\n========== PHASE 13A ==========")


# ==================================================
# 1. ORIGINAL EVENT METADATA
# ==================================================

labels = pd.read_csv(
    ROOT / "ESA-Mission1" / "labels.csv",
    dtype={"ID": str}
)

types = pd.read_csv(
    ROOT / "ESA-Mission1" / "anomaly_types.csv",
    dtype={"ID": str}
)

labels["StartTime"] = pd.to_datetime(
    labels["StartTime"],
    utc=True
)

labels["EndTime"] = pd.to_datetime(
    labels["EndTime"],
    utc=True
)

labels = labels.merge(
    types[["ID", "Category"]],
    on="ID",
    how="left",
    validate="many_to_one"
)

official = labels[
    (labels["Category"].str.strip() == "Anomaly")
    &
    (labels["Channel"].isin(CHANNELS))
].copy()

assert len(official) > 0

events = official.groupby("ID").agg(
    onset=("StartTime", "min"),
    event_end=("EndTime", "max")
)

event_onsets = {
    str(k): int(v.value)
    for k, v in events["onset"].items()
}

event_ends = {
    str(k): int(v.value)
    for k, v in events["event_end"].items()
}

print(
    "Selected-channel official events:",
    len(events)
)


# ==================================================
# 2. VERIFIED VALIDATION WINDOW METADATA
# ==================================================

metadata = []

with np.load(
    R / "phase9c"
    / "validation_official_anomalies.npz"
) as d:

    starts = d["start_ns"].astype(np.int64)
    ends = d["end_ns"].astype(np.int64)
    ids = d["event_id"].astype(str)

    assert len(starts) == 388

    for i, (s, e, event_id) in enumerate(
        zip(starts, ends, ids)
    ):

        assert event_id in event_onsets

        onset = event_onsets[event_id]

        assert onset <= s <= e
        assert e <= event_ends[event_id]

        metadata.append({
            "label": 1,
            "class_row": i,
            "start_ns": int(s),
            "end_ns": int(e),
            "event_key": event_id,
            "onset_ns": onset
        })


with np.load(
    R / "phase9b"
    / "validation_attacks.npz"
) as d:

    y = d["y"]

    starts = d[
        "target_start_ns"
    ].astype(np.int64)

    ends = d[
        "target_end_ns"
    ].astype(np.int64)

    for label in [2, 3]:

        indices = np.flatnonzero(y == label)

        assert len(indices) == 300

        for row, i in enumerate(indices):

            s = int(starts[i])
            e = int(ends[i])

            onset = (
                s
                + ATTACK_START_STEP
                * GRID_SECONDS * NS
            )

            assert s < onset <= e

            metadata.append({
                "label": label,
                "class_row": row,
                "start_ns": s,
                "end_ns": e,
                "event_key":
                    f"sim_{label}_{row:04d}",
                "onset_ns": onset
            })

meta = pd.DataFrame(metadata)

assert len(meta) == 988

assert not meta.duplicated(
    ["label", "class_row"]
).any()

assert (
    meta["end_ns"] - meta["start_ns"]
    ==
    (WINDOW_STEPS - 1)
    * GRID_SECONDS * NS
).all()

print("Validation anomaly metadata: PASSED")


# ==================================================
# 3. LOAD EXISTING DETECTOR PREDICTIONS
# ==================================================

families = [
    (
        "DTAAD",
        R / "phase11a"
        / "adaptive_optimization"
    ),
    (
        "PatchAD",
        R / "phase11b"
        / "adaptive_optimization"
    )
]

window_tables = []
event_tables = []
metric_rows = []

reference_windows = None


def get_prediction_column(df):

    candidates = [
        "prediction",
        "pred",
        "binary_prediction",
        "predicted_label",
        "predicted",
        "y_pred",
        "alert"
    ]

    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        f"Prediction column missing: "
        f"{df.columns.tolist()}"
    )


for family, folder in families:

    detector = pd.read_csv(
        folder / "chronological_predictions.csv",
        low_memory=False,
        dtype={
            "start_ns": "int64",
            "end_ns": "int64"
        }
    )

    policies = pd.read_csv(
        folder / "selected_policy_comparison.csv"
    )

    pred_col = get_prediction_column(detector)

    # Evaluate all previously selected configurations,
    # including pure DL and statistical hybrids.

    for config in [
        "DL_pooled",
        "DL_classwise",
        "Hybrid_pooled",
        "Hybrid_classwise"
    ]:

        selected = policies[
            policies["configuration"] == config
        ].iloc[0]

        policy_names = list(dict.fromkeys([
            "fixed",
            selected["policy"]
        ]))

        for policy in policy_names:

            subset = detector[
                (detector["configuration"] == config)
                &
                (detector["policy"] == policy)
            ].copy()

            assert len(subset) == 11320

            keys = [
                "label",
                "class_row",
                "start_ns",
                "end_ns"
            ]

            assert not subset.duplicated(keys).any()

            alignment = subset[keys].sort_values(
                keys
            ).reset_index(drop=True)

            if reference_windows is None:
                reference_windows = alignment
            else:
                assert alignment.equals(
                    reference_windows
                ), "Evaluation window mismatch"

            alert = subset[pred_col].to_numpy()

            assert set(
                np.unique(alert)
            ).issubset({0, 1})

            subset["alert_binary"] = alert

            positive = subset[
                subset["label"] > 0
            ].copy()

            assert len(positive) == 600

            assert positive["label"].value_counts(
            ).to_dict() == {
                1: 240,
                2: 180,
                3: 180
            }

            # Exact timestamps must match.
            # No approximate timestamp matching.

            positive = positive.merge(
                meta,
                on=keys,
                how="left",
                validate="one_to_one"
            )

            assert positive[
                "onset_ns"
            ].notna().all()

            positive["onset_ns"] = positive[
                "onset_ns"
            ].astype(np.int64)

            positive["family"] = family
            positive["configuration"] = config
            positive["policy"] = policy

            positive["delay_seconds"] = (
                positive["end_ns"]
                - positive["onset_ns"]
            ) / NS

            assert (
                positive["delay_seconds"] >= 0
            ).all()

            simulated = positive[
                positive["label"].isin([2, 3])
            ]

            assert (
                simulated["delay_seconds"] == 630
            ).all()

            window_tables.append(positive)

            # ======================================
            # 4. EVENT-WISE FIRST ALERT
            # ======================================

            rows = []

            for (label, event_key), group in (
                positive.groupby(
                    ["label", "event_key"]
                )
            ):

                group = group.sort_values("end_ns")

                detected = group[
                    group["alert_binary"] == 1
                ]

                onset = int(
                    group["onset_ns"].iloc[0]
                )

                assert group[
                    "onset_ns"
                ].nunique() == 1

                first_available = int(
                    group["end_ns"].min()
                )

                first_alert = (
                    int(detected["end_ns"].min())
                    if len(detected)
                    else None
                )

                delay = (
                    (first_alert - onset) / NS
                    if first_alert is not None
                    else np.nan
                )

                additional_delay = (
                    (first_alert - first_available)
                    / NS
                    if first_alert is not None
                    else np.nan
                )

                # Exact nanosecond timestamps saved
                # as strings to avoid float rounding.

                rows.append({
                    "family": family,
                    "configuration": config,
                    "policy": policy,
                    "label": int(label),
                    "category": NAMES[int(label)],
                    "event_key": str(event_key),

                    "onset_ns": str(onset),

                    "first_available_ns":
                        str(first_available),

                    "first_alert_ns":
                        str(first_alert)
                        if first_alert is not None
                        else "",

                    "last_available_ns":
                        str(int(group["end_ns"].max())),

                    "retained_windows": len(group),

                    "detected_windows": len(detected),

                    "detected": bool(len(detected)),

                    "first_available_delay_seconds":
                        (first_available - onset) / NS,

                    "detection_delay_seconds": delay,

                    "additional_delay_seconds":
                        additional_delay,

                    "left_truncated":
                        bool(
                            first_available - onset
                            >
                            (WINDOW_STEPS - 1)
                            * GRID_SECONDS * NS
                        ) if label == 1 else False
                })

            event_df = pd.DataFrame(rows)

            event_tables.append(event_df)

            # ======================================
            # 5. SUMMARY METRICS
            # ======================================

            for label, group in event_df.groupby(
                "label"
            ):

                detected = group[group["detected"]]

                delays = detected[
                    "detection_delay_seconds"
                ]

                metric_rows.append({
                    "family": family,
                    "configuration": config,
                    "policy": policy,
                    "label": int(label),
                    "category": NAMES[int(label)],

                    "eligible_events": len(group),
                    "detected_events": len(detected),

                    "missed_events":
                        len(group) - len(detected),

                    "event_coverage":
                        len(detected) / len(group),

                    "mean_delay_seconds":
                        delays.mean(),

                    "median_delay_seconds":
                        delays.median(),

                    "p95_delay_seconds":
                        delays.quantile(0.95),

                    "min_delay_seconds":
                        delays.min(),

                    "max_delay_seconds":
                        delays.max(),

                    "median_additional_delay_seconds":
                        detected[
                            "additional_delay_seconds"
                        ].median(),

                    "left_truncated_events":
                        int(group["left_truncated"].sum())
                })


windows = pd.concat(
    window_tables,
    ignore_index=True
)

event_results = pd.concat(
    event_tables,
    ignore_index=True
)

metrics = pd.DataFrame(metric_rows)

windows.to_csv(
    OUT / "anomaly_window_predictions.csv",
    index=False
)

event_results.to_csv(
    OUT / "event_detection_results.csv",
    index=False
)

metrics.to_csv(
    OUT / "event_latency_summary.csv",
    index=False
)

print("\nCross-model evaluation alignment: PASSED")


# ==================================================
# 6. PAIRED FIXED VS ADAPTIVE ANALYSIS
# ==================================================

paired_tables = []
paired_summary = []

for (family, config), group in (
    event_results.groupby(
        ["family", "configuration"]
    )
):

    fixed = group[
        group["policy"] == "fixed"
    ]

    adaptive = group[
        group["policy"] != "fixed"
    ]

    if adaptive.empty:
        continue

    for policy, adapt in adaptive.groupby("policy"):

        pair = fixed.merge(
            adapt,
            on=["label", "event_key"],
            suffixes=("_fixed", "_adaptive"),
            validate="one_to_one"
        )

        assert len(pair) == len(fixed) == len(adapt)

        pair["family"] = family
        pair["configuration"] = config
        pair["adaptive_policy"] = policy

        both = (
            pair["detected_fixed"]
            & pair["detected_adaptive"]
        )

        pair["detected_by_both"] = both

        pair["delay_reduction_seconds"] = (
            pair["detection_delay_seconds_fixed"]
            -
            pair["detection_delay_seconds_adaptive"]
        ).where(both)

        paired_tables.append(pair)

        for label, p in pair.groupby("label"):

            common = p[p["detected_by_both"]]

            reductions = common[
                "delay_reduction_seconds"
            ]

            paired_summary.append({
                "family": family,
                "configuration": config,
                "policy": policy,
                "category": NAMES[int(label)],

                "eligible_events": len(p),

                "detected_by_both": len(common),

                "fixed_only": int((
                    p["detected_fixed"]
                    & ~p["detected_adaptive"]
                ).sum()),

                "adaptive_only": int((
                    ~p["detected_fixed"]
                    & p["detected_adaptive"]
                ).sum()),

                "missed_by_both": int((
                    ~p["detected_fixed"]
                    & ~p["detected_adaptive"]
                ).sum()),

                "adaptive_faster":
                    int((reductions > 0).sum()),

                "adaptive_slower":
                    int((reductions < 0).sum()),

                "equal_delay":
                    int((reductions == 0).sum()),

                "median_paired_reduction_seconds":
                    reductions.median(),

                "mean_paired_reduction_seconds":
                    reductions.mean()
            })

assert len(paired_tables) > 0

paired = pd.concat(
    paired_tables,
    ignore_index=True
)

paired_metrics = pd.DataFrame(paired_summary)

paired.to_csv(
    OUT / "paired_event_comparison.csv",
    index=False
)

paired_metrics.to_csv(
    OUT / "paired_latency_summary.csv",
    index=False
)

print("\n========== EVENT LATENCY RESULTS ==========")

print(metrics[[
    "family",
    "configuration",
    "policy",
    "category",
    "eligible_events",
    "detected_events",
    "missed_events",
    "median_delay_seconds"
]].to_string(index=False))

print("\n========== PAIRED LATENCY RESULTS ==========")

print(paired_metrics.to_string(index=False))


# ==================================================
# 7. GRAPH HELPERS
# ==================================================

def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUT / f"{name}.svg",
        bbox_inches="tight"
    )

    plt.close(fig)


def short_name(family, config, policy):

    config = config.replace(
        "DL_", ""
    ).replace(
        "Hybrid_", "H-"
    )

    return f"{family}\n{config}\n{policy}"


# Pure DL configurations for main report figures.
# Hybrid results remain in complete CSV tables.

main = metrics[
    metrics["configuration"].str.startswith("DL_")
].copy()

main["name"] = [
    short_name(f, c, p)
    for f, c, p in zip(
        main["family"],
        main["configuration"],
        main["policy"]
    )
]

op = main[
    main["label"] == 1
].copy()

names = op["name"].tolist()

colors = [
    COLORS["fixed"]
    if p == "fixed"
    else COLORS["adaptive"]
    for p in op["policy"]
]


# ==================================================
# 8. GRAPH 01: OPERATIONAL DETECTION DELAY
# ==================================================

fig, ax = plt.subplots(figsize=(12, 6))

values = op[
    "median_delay_seconds"
].to_numpy() / 60

bars = ax.bar(
    range(len(op)),
    values,
    color=colors
)

ax.set_xticks(
    range(len(op)),
    names,
    rotation=15,
    ha="right"
)

for i, value in enumerate(values):

    if np.isfinite(value):

        ax.annotate(
            f"{value:.1f}",
            (i, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center"
        )

    else:

        ax.text(
            i, 0,
            "No detections",
            rotation=90
        )

ax.set_ylabel("Median delay (minutes)")

ax.set_title(
    "Operational anomaly detection delay\n"
    "Detected retained events only"
)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "01_operational_detection_delay"
)


# ==================================================
# 9. GRAPH 02: EVENT COVERAGE BY CATEGORY
# ==================================================

pivot = main.pivot(
    index="name",
    columns="category",
    values="event_coverage"
).reindex(names)

fig, ax = plt.subplots(figsize=(13, 6))

pivot[
    ["Operational", "Manipulation", "Replay"]
].mul(100).plot(
    kind="bar",
    ax=ax,
    color=["#5470a8", "#d18b47", "#087f8c"],
    rot=15
)

ax.set_ylabel("Detected eligible events (%)")
ax.set_xlabel("")
ax.set_ylim(0, 108)

ax.set_title(
    "Event detection coverage by anomaly category"
)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "02_event_detection_coverage"
)


# ==================================================
# 10. GRAPH 03: DETECTED AND MISSED EVENTS
# ==================================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    range(len(op)),
    op["detected_events"],
    label="Detected",
    color="#087f8c"
)

ax.bar(
    range(len(op)),
    op["missed_events"],
    bottom=op["detected_events"],
    label="Missed",
    color="#d18b47"
)

ax.set_xticks(
    range(len(op)),
    names,
    rotation=15,
    ha="right"
)

ax.set_ylabel("Number of operational events")

ax.set_title(
    "Detected versus missed retained operational events"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "03_detected_missed_operational_events"
)


# ==================================================
# 11. GRAPH 04: DELAY DISTRIBUTION
# ==================================================

fig, ax = plt.subplots(figsize=(12, 6))

box_data = []
box_names = []

for row in op.itertuples(index=False):

    g = event_results[
        (event_results["family"] == row.family)
        &
        (
            event_results["configuration"]
            == row.configuration
        )
        &
        (event_results["policy"] == row.policy)
        &
        (event_results["label"] == 1)
        &
        event_results["detected"]
    ]

    if len(g):

        box_data.append(
            g["detection_delay_seconds"].to_numpy()
            / 60
        )

        box_names.append(row.name)

if box_data:

    ax.boxplot(
        box_data,
        tick_labels=box_names,
        showmeans=True
    )

    ax.tick_params(axis="x", labelrotation=15)

else:

    ax.text(
        0.5, 0.5,
        "No detected operational events",
        transform=ax.transAxes,
        ha="center"
    )

ax.set_ylabel("Detection delay (minutes)")

ax.set_title(
    "Operational detection delay distribution\n"
    "Conditional on successful detection"
)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "04_operational_delay_distribution"
)


# ==================================================
# 12. GRAPH 05: PAIRED DELAY CHANGE
# ==================================================

p = paired_metrics[
    (paired_metrics["category"] == "Operational")
    &
    paired_metrics[
        "configuration"
    ].str.startswith("DL_")
].copy()

fig, ax = plt.subplots(figsize=(10, 6))

p_names = [
    short_name(f, c, policy)
    for f, c, policy in zip(
        p["family"],
        p["configuration"],
        p["policy"]
    )
]

reductions = (
    p["median_paired_reduction_seconds"]
    .to_numpy() / 60
)

ax.bar(
    range(len(p)),
    reductions,
    color=[
        "#087f8c" if v >= 0 else "#d18b47"
        for v in reductions
    ]
)

ax.axhline(0, color="black", linewidth=1)

for i, row in enumerate(
    p.itertuples(index=False)
):

    if np.isfinite(reductions[i]):

        ax.annotate(
            f"{reductions[i]:.1f} min\n"
            f"n={row.detected_by_both}",
            (i, reductions[i]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center"
        )

    else:

        ax.text(i, 0, "No common events")

ax.set_xticks(range(len(p)), p_names)

ax.set_ylabel("Fixed minus adaptive delay (minutes)")

ax.set_title(
    "Paired operational latency comparison\n"
    "Positive values indicate faster adaptive detection"
)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "05_paired_latency_reduction"
)


# ==================================================
# 13. GRAPHS 06-08: EVENT TIMELINES
# ==================================================

# Use the same deterministic example event for
# fixed and adaptive policies within each category.
# Select earliest eligible event, not best result.

focus = windows[
    (windows["family"] == "PatchAD")
    &
    (windows["configuration"] == "DL_pooled")
].copy()

for label, filename in [
    (1, "06_operational_event_timeline"),
    (2, "07_manipulation_event_timeline"),
    (3, "08_replay_event_timeline")
]:

    category = focus[
        focus["label"] == label
    ].copy()

    first_key = category.sort_values(
        ["onset_ns", "event_key"]
    ).iloc[0]["event_key"]

    example = category[
        category["event_key"] == first_key
    ].copy()

    onset = int(example["onset_ns"].iloc[0])

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, (policy, group) in enumerate(
        example.groupby("policy")
    ):

        group = group.sort_values("end_ns")

        t = (
            group["end_ns"].to_numpy()
            - onset
        ) / (NS * 60)

        ax.scatter(
            t,
            np.full(len(t), i),
            color="#94a3b8",
            marker="o",
            s=35,
            label=(
                "Retained window completion"
                if i == 0 else None
            )
        )

        alerts = group[
            group["alert_binary"] == 1
        ]

        if len(alerts):

            alert_times = (
                alerts["end_ns"].to_numpy()
                - onset
            ) / (NS * 60)

            ax.scatter(
                alert_times,
                np.full(len(alert_times), i),
                marker="^",
                s=70,
                color="#087f8c",
                label=f"{policy}: alert"
            )

            first = alert_times.min()

            ax.annotate(
                f"First alert: {first:.1f} min",
                (first, i),
                xytext=(5, 12),
                textcoords="offset points"
            )

        else:

            ax.text(
                t.max(), i + 0.1,
                "Missed"
            )

    policy_labels = [
        policy
        for policy, _ in example.groupby("policy")
    ]

    ax.set_yticks(
        range(len(policy_labels)),
        policy_labels
    )

    ax.axvline(
        0,
        color="#c24141",
        linestyle="--",
        label="Anomaly onset"
    )

    ax.set_xlabel("Minutes from anomaly onset")

    ax.set_title(
        f"{NAMES[label]}: retained-window timeline\n"
        f"PatchAD pooled | Event {first_key}"
    )

    ax.set_ylim(-0.5, len(policy_labels) - 0.3)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(fig, filename)


# ==================================================
# 14. FINAL INTEGRITY CHECKS
# ==================================================

assert (
    metrics["detected_events"]
    + metrics["missed_events"]
    == metrics["eligible_events"]
).all()

assert metrics[
    "event_coverage"
].between(0, 1).all()

sim_detected = event_results[
    event_results["label"].isin([2, 3])
    &
    event_results["detected"]
]

assert (
    sim_detected["detection_delay_seconds"] == 630
).all()

pngs = sorted(OUT.glob("*.png"))
svgs = sorted(OUT.glob("*.svg"))

assert len(pngs) == 8
assert len(svgs) == 8

assert all(
    p.stat().st_size > 0
    for p in pngs + svgs
)

summary = {
    "phase": "13A",

    "evaluation_type":
        "exploratory retained-window validation",

    "evaluation_windows_per_policy": 11320,

    "anomaly_windows_per_policy": 600,

    "grid_seconds": GRID_SECONDS,

    "window_steps": WINDOW_STEPS,

    "simulated_attack_onset_step_zero_based":
        ATTACK_START_STEP,

    "simulated_detected_delay_seconds": 630,

    "operational_onset_definition":
        "earliest selected-channel official label onset",

    "alert_timestamp_definition":
        "retained window completion time",

    "operational_events_in_evaluation":
        int(event_results.loc[
            event_results["label"] == 1,
            "event_key"
        ].nunique()),

    "paired_comparison_performed": True,

    "missed_events_reported": True,

    "continuous_stream_evaluation": False,

    "computational_latency_included": False,

    "benchmark_latency_comparison_performed": False,

    "test_data_used": False,

    "models_retrained": False,

    "graphs_png": len(pngs),

    "graphs_svg": len(svgs),

    "runtime_seconds":
        time.perf_counter() - START
}

with open(
    OUT / "latency_analysis_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=2)

print("\n========== FINAL LATENCY SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("\n========== GENERATED FIGURES ==========")

for p in pngs:
    print(p.name)

print("\nResults saved:", OUT)

print("\nPHASE_13A_LATENCY_ANALYSIS_COMPLETED")

print("Original datasets unchanged.")
print("Original model weights unchanged.")
print("Independent test data untouched.")
