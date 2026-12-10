
"""
Phase 11B.3
Independent PatchAD-inspired training and optimization.

Normal-only training.
Validation-only configuration selection.
Pure DL and hybrid scores evaluated separately.
Test data untouched.
"""

from pathlib import Path
import importlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

OUT = R / "phase11b" / "training_optimization"
OUT.mkdir(parents=True, exist_ok=True)

arch = importlib.import_module("11B2_patchad_model")

SEED = 42
BATCH = 128
TARGET = 0.80
EPS = 1e-8

assert torch.cuda.is_available()

DEVICE = torch.device("cuda")

arch.set_seed(SEED)

START = time.perf_counter()

print("\n========== PHASE 11B.3 ==========")
print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# 2. LOAD VERIFIED DATASETS
# ==================================================

with np.load(R / "phase9a1/train_normal.npz") as d:
    train = d["X"].astype(np.float32)

with np.load(R / "phase9a1/validation_normal.npz") as d:
    normal = d["X"].astype(np.float32)
    normal_start = d["start_ns"].astype(np.int64)
    normal_end = d["end_ns"].astype(np.int64)

with np.load(
    R / "phase9c/validation_official_anomalies.npz"
) as d:

    operational = d["X"].astype(np.float32)
    op_start = d["start_ns"].astype(np.int64)
    op_end = d["end_ns"].astype(np.int64)
    op_events = d["event_id"].astype(str)

with np.load(
    R / "phase9b/validation_attacks.npz"
) as d:

    attack_X = d["X"].astype(np.float32)
    attack_y = d["y"]

    attack_start = d["target_start_ns"].astype(np.int64)
    attack_end = d["target_end_ns"].astype(np.int64)

    manipulation = attack_X[attack_y == 2]
    replay = attack_X[attack_y == 3]

groups = [
    normal,
    operational,
    manipulation,
    replay
]

assert train.shape == (18947, 20, 3)

assert [len(x) for x in groups] == [
    17868, 388, 300, 300
]

for X in [train] + groups:

    assert X.shape[1:] == (20, 3)
    assert np.isfinite(X).all()

val = np.concatenate(groups)

labels = np.concatenate([
    np.full(len(x), i, dtype=int)
    for i, x in enumerate(groups)
])

binary = (labels != 0).astype(int)

starts = np.concatenate([
    normal_start,
    op_start,
    attack_start[attack_y == 2],
    attack_start[attack_y == 3]
])

ends = np.concatenate([
    normal_end,
    op_end,
    attack_end[attack_y == 2],
    attack_end[attack_y == 3]
])

events = np.concatenate([
    np.full(len(normal), "", dtype=str),
    op_events,
    np.full(len(manipulation), "", dtype=str),
    np.full(len(replay), "", dtype=str)
])

names = [
    "Normal",
    "Operational anomaly",
    "Telemetry manipulation",
    "Replay attack"
]

metadata = pd.DataFrame({
    "class_row": np.concatenate([
        np.arange(len(x))
        for x in groups
    ]),
    "label": labels,
    "class_name": [names[i] for i in labels],
    "start_ns": starts,
    "end_ns": ends,
    "event_id": events,
    "binary_label": binary
})

assert (ends >= starts).all()

# Cross-model alignment verification.

previous = pd.read_csv(
    R / "phase11a"
    / "advanced_optimization"
    / "selected_validation_scores.csv",
    dtype={"event_id": "string"},
    low_memory=False
)

for col in [
    "label",
    "class_row",
    "start_ns",
    "end_ns"
]:

    assert np.array_equal(
        metadata[col].to_numpy(),
        previous[col].to_numpy()
    ), f"Cross-model alignment failed: {col}"

print("Dataset and cross-model alignment: PASSED")
print("Train:", train.shape)
print("Validation:", val.shape)


# ==================================================
# 3. EXPERIMENT CONFIGURATIONS
# ==================================================

configs = [
    dict(
        name="P1_REFERENCE",
        patches=[2, 4, 5],
        hidden=32,
        depth=2,
        mask=0.0,
        epochs=20,
        lr=0.001
    ),
    dict(
        name="P2_LIGHTWEIGHT",
        patches=[2, 4, 5],
        hidden=16,
        depth=2,
        mask=0.0,
        epochs=20,
        lr=0.001
    ),
    dict(
        name="P3_WIDE",
        patches=[2, 4, 5],
        hidden=64,
        depth=2,
        mask=0.0,
        epochs=25,
        lr=0.0005
    ),
    dict(
        name="P4_DEEP",
        patches=[2, 4, 5],
        hidden=32,
        depth=3,
        mask=0.0,
        epochs=25,
        lr=0.0005
    ),
    dict(
        name="P5_DENOISING",
        patches=[2, 4, 5],
        hidden=32,
        depth=2,
        mask=0.15,
        epochs=20,
        lr=0.001
    ),
    dict(
        name="P6_ALTERNATIVE_SCALES",
        patches=[4, 5, 10],
        hidden=32,
        depth=2,
        mask=0.15,
        epochs=20,
        lr=0.001
    )
]

with open(OUT / "configurations.json", "w") as f:
    json.dump(configs, f, indent=2)


# ==================================================
# 4. TRAIN-ONLY STATISTICAL REFERENCE
# ==================================================

def telemetry_features(X):

    X = X.astype(np.float64)
    diff = np.diff(X, axis=1)

    return np.concatenate([
        X.mean(axis=1),
        X.std(axis=1),
        X.min(axis=1),
        X.max(axis=1),
        np.abs(diff).mean(axis=1),
        np.abs(diff).max(axis=1),
        X[:, -1] - X[:, 0]
    ], axis=1)


tf = telemetry_features(train)
vf = telemetry_features(val)

center = np.median(tf, axis=0)

scale = np.maximum(
    np.quantile(tf, 0.75, axis=0)
    - np.quantile(tf, 0.25, axis=0),
    1e-4
)

td = np.abs((tf - center) / scale)
vd = np.abs((vf - center) / scale)


def normalize(reference, values):

    q95 = max(
        float(np.quantile(reference, 0.95)),
        EPS
    )

    return np.log1p(
        np.maximum(values, 0) / q95
    )


train_level = td[:, :3].mean(axis=1)
train_stat = td.mean(axis=1)

level_norm = normalize(
    train_level,
    vd[:, :3].mean(axis=1)
)

stat_norm = normalize(
    train_stat,
    vd.mean(axis=1)
)

np.savez(
    OUT / "statistical_reference.npz",
    center=center,
    scale=scale,
    level_q95=np.quantile(train_level, 0.95),
    stat_q95=np.quantile(train_stat, 0.95)
)


# ==================================================
# 5. TRAINING FUNCTION
# ==================================================

def train_model(cfg, folder):

    arch.set_seed(SEED)

    model = arch.SatellitePatchAD(
        steps=20,
        channels=3,
        patch_sizes=tuple(cfg["patches"]),
        hidden=cfg["hidden"],
        depth=cfg["depth"],
        dropout=0.05
    ).to(DEVICE)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train)),
        batch_size=BATCH,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"],
        eta_min=cfg["lr"] * 0.1
    )

    history = []

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    begin = time.perf_counter()

    for epoch in range(1, cfg["epochs"] + 1):

        model.train()

        totals = {
            "loss": 0.0,
            "reconstruction": 0.0,
            "alignment": 0.0,
            "projection": 0.0,
            "variance": 0.0
        }

        count = 0

        for (x,) in loader:

            x = x.to(DEVICE, non_blocking=True)

            # Denoising extension:
            # corrupted input, clean reconstruction target.

            if cfg["mask"] > 0:

                mask = torch.rand_like(x) < cfg["mask"]

                model_input = x.masked_fill(
                    mask, 0.0
                )

            else:

                model_input = x

            optimizer.zero_grad(set_to_none=True)

            outputs = model(model_input)

            loss, details = arch.compute_loss(
                x,
                outputs
            )

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True
            )

            optimizer.step()

            totals["loss"] += loss.item() * len(x)

            for key, value in details.items():

                totals[key] += value.item() * len(x)

            count += len(x)

        assert count == len(train)

        scheduler.step()

        row = {
            "epoch": epoch,
            **{
                key: value / count
                for key, value in totals.items()
            }
        }

        history.append(row)

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == cfg["epochs"]
        ):

            print(
                f"Epoch {epoch:02d}/{cfg['epochs']}"
                f" | Loss={row['loss']:.8f}"
                f" | Reconstruction="
                f"{row['reconstruction']:.8f}",
                flush=True
            )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - begin

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    model_path = folder / "model.pt"

    torch.save(model.state_dict(), model_path)

    pd.DataFrame(history).to_csv(
        folder / "training_history.csv",
        index=False
    )

    info = {
        **cfg,
        "seed": SEED,
        "parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "training_seconds": elapsed,
        "peak_gpu_memory_mib": peak_memory,
        "first_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "model_size_bytes": model_path.stat().st_size
    }

    return model, info


# ==================================================
# 6. EXTRACT ANOMALY SCORE COMPONENTS
# ==================================================

def extract_scores(model, X):

    model.eval()

    collected = {}

    with torch.inference_mode():

        for start in range(0, len(X), BATCH):

            x = torch.as_tensor(
                X[start:start+BATCH],
                dtype=torch.float32,
                device=DEVICE
            )

            outputs = model(x)

            scores = arch.anomaly_components(
                x,
                outputs
            )

            # Additional multiscale diagnostic.
            # Measures disagreement between scale
            # reconstruction outputs.

            recon = torch.stack([
                out["reconstruction"]
                for out in outputs
            ])

            disagreement = recon.var(
                dim=0,
                unbiased=False
            )

            scores["scale_disagreement_mean"] = (
                disagreement.mean(dim=(1, 2))
            )

            scores["scale_disagreement_max"] = (
                disagreement.amax(dim=(1, 2))
            )

            for key, value in scores.items():

                assert value.shape == (len(x),)
                assert torch.isfinite(value).all()
                assert (value >= 0).all()

                collected.setdefault(
                    key, []
                ).append(
                    value.cpu().numpy()
                )

    return {
        key: np.concatenate(values).astype(np.float64)
        for key, values in collected.items()
    }


# ==================================================
# 7. SCORE OPTIMIZATION
# ==================================================

def build_candidates(train_scores, val_scores):

    candidates = dict(val_scores)

    normalized = {
        key: normalize(
            train_scores[key],
            val_scores[key]
        )
        for key in val_scores
    }

    disc = normalized["discrepancy_mean"]
    rec = normalized["reconstruction_mean"]

    disc_max = normalized["discrepancy_max"]
    rec_max = normalized["reconstruction_max"]

    projection = normalized["projection_mean"]

    candidates["normalized_mean"] = (
        disc + rec
    ) / 2

    candidates["normalized_max"] = np.maximum(
        disc_max,
        rec_max
    )

    candidates["representation_fusion"] = (
        disc + projection
    ) / 2

    candidates["three_component_fusion"] = (
        disc + rec + projection
    ) / 3

    candidates["multiscale_fusion"] = (
        disc + rec
        + normalized["scale_disagreement_mean"]
    ) / 3

    for w in [0.25, 0.50, 0.75]:

        tag = int(w * 100)

        candidates[f"weighted_rec_{tag}"] = (
            w * rec + (1-w) * disc
        )

        candidates[f"hybrid_level_{tag}"] = (
            w * candidates["normalized_mean"]
            + (1-w) * level_norm
        )

        candidates[f"hybrid_stat_{tag}"] = (
            w * candidates["normalized_mean"]
            + (1-w) * stat_norm
        )

    return candidates


# ==================================================
# 8. THRESHOLD CALIBRATION
# ==================================================

def threshold_for_recall(scores, mask):

    positive = np.sort(scores[mask])[::-1]

    k = math.ceil(TARGET * len(positive))

    return float(positive[k-1])


def evaluate(model_name, method, scores, policy):

    if policy == "pooled_80":

        threshold = threshold_for_recall(
            scores,
            binary == 1
        )

    else:

        threshold = min(
            threshold_for_recall(
                scores,
                labels == c
            )
            for c in [1, 2, 3]
        )

    pred = (scores >= threshold).astype(int)

    fp = int(pred[labels == 0].sum())
    tp = int(pred[labels != 0].sum())

    result = {
        "model": model_name,
        "method": method,

        "method_type": (
            "Hybrid extension"
            if method.startswith("hybrid")
            else "Deep learning score"
        ),

        "policy": policy,
        "threshold": threshold,

        "precision": precision_score(
            binary, pred, zero_division=0
        ),

        "recall": recall_score(binary, pred),
        "f1": f1_score(binary, pred),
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
            binary, scores
        ),

        "average_precision": average_precision_score(
            binary, scores
        ),

        "fp": fp,
        "tp": tp,
        "tn": len(normal) - fp,
        "fn": int(binary.sum()) - tp
    }

    assert result["recall"] >= TARGET

    if policy == "classwise_80":

        assert min(
            result["operational_recall"],
            result["manipulation_recall"],
            result["replay_recall"]
        ) >= TARGET

    return result


# ==================================================
# 9. TRAIN AND EVALUATE ALL MODELS
# ==================================================

all_results = []
training_summaries = []
score_store = {}

for i, cfg in enumerate(configs, 1):

    name = cfg["name"]

    folder = OUT / name
    folder.mkdir(exist_ok=True)

    print(
        f"\n========== MODEL {i}/{len(configs)}"
        f" | {name} =========="
    )

    model, info = train_model(cfg, folder)

    print(
        "Training seconds:",
        round(info["training_seconds"], 2)
    )

    print("Extracting train-only score reference...")

    train_scores = extract_scores(model, train)

    print("Extracting validation scores...")

    # GPU warm-up.

    _ = extract_scores(model, normal[:128])

    torch.cuda.synchronize()

    begin = time.perf_counter()

    group_scores = [
        extract_scores(model, group)
        for group in groups
    ]

    val_scores = {
        key: np.concatenate([
            g[key] for g in group_scores
        ])
        for key in group_scores[0]
    }

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - begin

    info["component_extraction_seconds"] = elapsed

    info["amortized_ms_per_window"] = (
        elapsed * 1000 / len(val)
    )

    info["windows_per_second"] = (
        len(val) / elapsed
    )

    training_summaries.append(info)

    candidates = build_candidates(
        train_scores,
        val_scores
    )

    reference = {
        key: float(np.quantile(values, 0.95))
        for key, values in train_scores.items()
    }

    with open(
        folder / "score_reference.json", "w"
    ) as f:

        json.dump(reference, f, indent=2)

    score_df = metadata.copy()
    model_results = []

    for method, scores in candidates.items():

        assert len(scores) == len(val)
        assert np.isfinite(scores).all()

        score_store[(name, method)] = scores
        score_df[method] = scores

        for policy in [
            "pooled_80",
            "classwise_80"
        ]:

            result = evaluate(
                name,
                method,
                scores,
                policy
            )

            model_results.append(result)
            all_results.append(result)

    model_df = pd.DataFrame(model_results)

    model_df.to_csv(
        folder / "score_comparison.csv",
        index=False
    )

    score_df.to_csv(
        folder / "validation_scores.csv",
        index=False
    )

    with open(
        folder / "training_summary.json", "w"
    ) as f:

        json.dump(info, f, indent=2)

    for policy in [
        "pooled_80",
        "classwise_80"
    ]:

        best = model_df[
            model_df["policy"] == policy
        ].sort_values(
            ["fpr", "f1"],
            ascending=[True, False]
        ).iloc[0]

        print(
            f"{policy}"
            f" | Score={best['method']}"
            f" | FPR={best['fpr']:.4f}"
            f" | Recall={best['recall']:.4f}"
            f" | Operational="
            f"{best['operational_recall']:.4f}"
        )

    # Save cumulative results after each experiment.

    pd.DataFrame(all_results).to_csv(
        OUT / "all_experiment_results.csv",
        index=False
    )

    pd.DataFrame(training_summaries).to_csv(
        OUT / "training_comparison.csv",
        index=False
    )

    del model
    torch.cuda.empty_cache()


# ==================================================
# 10. SELECT BEST CONFIGURATIONS
# ==================================================

results = pd.DataFrame(all_results)

selected = {}

for policy, suffix in [
    ("pooled_80", "pooled"),
    ("classwise_80", "classwise")
]:

    subset = results[
        results["policy"] == policy
    ].sort_values(
        ["fpr", "f1"],
        ascending=[True, False]
    )

    selected[f"best_{suffix}"] = subset.iloc[0]

    selected[f"best_dl_{suffix}"] = subset[
        subset["method_type"] == "Deep learning score"
    ].iloc[0]

    selected[f"best_hybrid_{suffix}"] = subset[
        subset["method_type"] == "Hybrid extension"
    ].iloc[0]

cols = [
    "model",
    "method",
    "precision",
    "recall",
    "f1",
    "fpr",
    "operational_recall",
    "manipulation_recall",
    "replay_recall"
]

for policy in ["pooled_80", "classwise_80"]:

    print(f"\n========== TOP {policy} ==========")

    print(
        results[
            results["policy"] == policy
        ].sort_values(
            ["fpr", "f1"],
            ascending=[True, False]
        )[cols].head(10).to_string(index=False)
    )


# ==================================================
# 11. SAVE SELECTED SCORES
# ==================================================

selected_scores = metadata.copy()

for tag, row in selected.items():

    selected_scores[tag] = score_store[
        (row["model"], row["method"])
    ]

selected_scores.to_csv(
    OUT / "selected_validation_scores.csv",
    index=False
)

selected_df = pd.DataFrame([
    {
        **row.to_dict(),
        "selection": tag
    }
    for tag, row in selected.items()
])

selected_df.to_csv(
    OUT / "selected_configurations.csv",
    index=False
)


# ==================================================
# 12. PERFORMANCE GRAPHS
# ==================================================

plot_df = selected_df.set_index("selection")

ax = plot_df[[
    "precision",
    "recall",
    "f1",
    "fpr"
]].mul(100).plot(
    kind="bar",
    figsize=(14, 7),
    rot=20
)

ax.set_ylabel("Percentage (%)")

ax.set_title(
    "PatchAD-Inspired Model Performance"
)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "01_performance_comparison.png",
    dpi=300
)

plt.close()

ax = plot_df[[
    "operational_recall",
    "manipulation_recall",
    "replay_recall"
]].mul(100).plot(
    kind="bar",
    figsize=(14, 7),
    rot=20
)

ax.axhline(
    80,
    linestyle="--",
    color="red",
    label="80% target"
)

ax.set_ylim(0, 110)
ax.set_ylabel("Recall (%)")
ax.set_title("Classwise Detection Performance")
ax.legend()

plt.tight_layout()

plt.savefig(
    OUT / "02_classwise_comparison.png",
    dpi=300
)

plt.close()

pivot = results.groupby([
    "model", "policy"
])["fpr"].min().unstack()

ax = pivot.mul(100).plot(
    kind="bar",
    figsize=(14, 7),
    rot=20
)

ax.set_ylabel("Minimum FPR (%)")
ax.set_title("Architecture Optimization Comparison")
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "03_architecture_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 13. TRAINING LOSS GRAPHS
# ==================================================

fig, ax = plt.subplots(figsize=(12, 7))

for cfg in configs:

    history = pd.read_csv(
        OUT / cfg["name"]
        / "training_history.csv"
    )

    ax.plot(
        history["epoch"],
        history["loss"],
        label=cfg["name"]
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Training loss")
ax.set_title("PatchAD-Inspired Training Convergence")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "04_training_convergence.png",
    dpi=300
)

plt.close()


# ==================================================
# 14. PRELIMINARY CROSS-MODEL COMPARISON
# ==================================================

with open(
    R / "phase11a"
    / "advanced_optimization"
    / "advanced_optimization_summary.json"
) as f:

    dtaad_summary = json.load(f)

comparison_rows = []

for tag in [
    "best_dl_pooled",
    "best_dl_classwise",
    "best_hybrid_pooled",
    "best_hybrid_classwise"
]:

    comparison_rows.append({
        **dtaad_summary[tag],
        "family": "DTAAD-inspired",
        "selection": tag
    })

    comparison_rows.append({
        **selected[tag].to_dict(),
        "family": "PatchAD-inspired",
        "selection": tag
    })

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    OUT / "preliminary_cross_model_comparison.csv",
    index=False
)

print("\n========== CROSS-MODEL COMPARISON ==========")

print(
    comparison[[
        "family",
        "selection",
        "model",
        "precision",
        "recall",
        "f1",
        "fpr",
        "operational_recall"
    ]].to_string(index=False)
)


# ==================================================
# 15. FINAL SUMMARY
# ==================================================

summary = {
    "phase": "11B.3",
    "models_trained": len(configs),
    "total_evaluated_configurations": len(results),
    "training_seed": SEED,
    "training_normal_windows": len(train),
    "validation_windows": len(val),
    "exact_original_reproduction": False,
    "selection_split": "validation",
    "test_data_used": False,
    "runtime_seconds": time.perf_counter() - START
}

for tag, row in selected.items():

    summary[tag] = json.loads(
        row.to_json()
    )

with open(
    OUT / "patchad_optimization_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=2)

print("\n========== PATCHAD OPTIMIZATION SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("\nResults saved:", OUT)

print(
    "\nPHASE_11B3_PATCHAD_OPTIMIZATION_COMPLETED"
)

print("Original datasets unchanged.")
print("Previous DTAAD results preserved.")
print("Test data untouched.")
