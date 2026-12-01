
"""
Phase 11A.6
Advanced optimization of DTAAD-inspired prototype.

Experiments:
- Multi-step forecasting
- Masked reconstruction
- Robust loss
- Increased representation capacity
- Alternative anomaly scoring
- Pooled and classwise threshold calibration

Training: normal telemetry only.
Selection: validation only.
Test data untouched.

These are proposed architectural extensions,
not exact reproduction of original DTAAD.
"""

from pathlib import Path
import importlib
import json
import math
import random
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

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

OUT = R / "phase11a" / "advanced_optimization"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH = 128
TARGET = 0.80
EPS = 1e-8

assert torch.cuda.is_available()

DEVICE = torch.device("cuda")

arch = importlib.import_module(
    "11A2_dtaad_model"
)

Branch = arch.TemporalAttentionBranch

print("\n========== PHASE 11A.6 ==========")
print("GPU:", torch.cuda.get_device_name(0))


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ==================================================
# 2. LOAD VERIFIED DATASETS
# ==================================================

with np.load(R / "phase9a1/train_normal.npz") as d:
    train = d["X"].astype(np.float32)

with np.load(R / "phase9a1/validation_normal.npz") as d:
    normal = d["X"].astype(np.float32)

with np.load(
    R / "phase9c/validation_official_anomalies.npz"
) as d:
    operational = d["X"].astype(np.float32)

with np.load(
    R / "phase9b/validation_attacks.npz"
) as d:

    manipulation = d["X"][d["y"] == 2].astype(
        np.float32
    )

    replay = d["X"][d["y"] == 3].astype(
        np.float32
    )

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

print("Training:", train.shape)
print("Validation:", val.shape)


# ==================================================
# 3. VERIFY PREVIOUS RESULTS
# ==================================================

PREVIOUS = R / "phase11a" / "score_optimization"

previous_scores = pd.read_csv(
    PREVIOUS / "all_candidate_scores.csv",
    float_precision="round_trip"
)

previous_results = pd.read_csv(
    PREVIOUS / "all_score_comparisons.csv"
)

assert np.array_equal(
    previous_scores["label"].to_numpy(),
    labels
)

expected_rows = np.concatenate([
    np.arange(len(x))
    for x in groups
])

assert np.array_equal(
    previous_scores["class_row"].to_numpy(),
    expected_rows
)

assert len(previous_scores) == len(val)

print("Previous results alignment: PASSED")


# ==================================================
# 4. ADVANCED ARCHITECTURE
# ==================================================

class AdvancedSatelliteDTAAD(nn.Module):

    def __init__(
        self,
        hidden=32,
        horizon=3,
        heads=4
    ):

        super().__init__()

        self.horizon = horizon

        # Three telemetry channels
        # plus three explicit mask indicators.

        self.local_branch = Branch(
            input_channels=6,
            hidden_dim=hidden,
            heads=heads,
            dilations=[1, 1]
        )

        # Masked context, mask indicators
        # and local reconstruction feedback.

        self.global_branch = Branch(
            input_channels=9,
            hidden_dim=hidden,
            heads=heads,
            dilations=[1, 2, 4, 8]
        )

        self.local_reconstruction = nn.Linear(
            hidden,
            3
        )

        self.local_forecast = nn.Linear(
            hidden,
            horizon * 3
        )

        self.global_forecast = nn.Linear(
            hidden,
            horizon * 3
        )

        self.reconstruction = nn.Linear(
            hidden * 2,
            3
        )

    def forward(self, x, mask=None):

        h = self.horizon

        context = x[:, :-h, :]

        if mask is None:

            mask = torch.zeros_like(
                context,
                dtype=torch.bool
            )

        visible = context.masked_fill(
            mask,
            0.0
        )

        mask_float = mask.to(
            context.dtype
        )

        local_input = torch.cat([
            visible,
            mask_float
        ], dim=-1)

        local = self.local_branch(
            local_input
        )

        local_rec = self.local_reconstruction(
            local
        )

        # Feedback must not expose masked values.

        feedback = (
            visible - local_rec
        ).square()

        feedback = feedback.masked_fill(
            mask,
            0.0
        )

        global_input = torch.cat([
            visible,
            mask_float,
            feedback
        ], dim=-1)

        global_ = self.global_branch(
            global_input
        )

        local_prediction = self.local_forecast(
            local[:, -1]
        ).reshape(-1, h, 3)

        global_prediction = self.global_forecast(
            global_[:, -1]
        ).reshape(-1, h, 3)

        combined = torch.cat([
            local,
            global_
        ], dim=-1)

        reconstruction = self.reconstruction(
            combined
        )

        return {
            "local": local_prediction,
            "global": global_prediction,
            "reconstruction": reconstruction
        }


# ==================================================
# 5. TRAINING OBJECTIVE
# ==================================================

def loss_function(
    x,
    outputs,
    mask,
    horizon,
    loss_type
):

    target = x[:, -horizon:]
    context = x[:, :-horizon]

    if loss_type == "smooth_l1":

        criterion = lambda a, b: F.smooth_l1_loss(
            a,
            b,
            reduction="none",
            beta=0.1
        )

    else:

        criterion = lambda a, b: (
            a - b
        ).square()

    local_loss = criterion(
        outputs["local"],
        target
    ).mean()

    global_loss = criterion(
        outputs["global"],
        target
    ).mean()

    rec_error = criterion(
        outputs["reconstruction"],
        context
    )

    # Emphasize reconstruction of hidden values.

    weights = 1.0 + 3.0 * mask.float()

    rec_loss = (
        rec_error * weights
    ).sum() / weights.sum()

    return (
        0.35 * local_loss +
        0.35 * global_loss +
        0.30 * rec_loss
    )


# ==================================================
# 6. EXPERIMENT CONFIGURATIONS
# ==================================================

configs = [
    {
        "name": "V2_H1_MSE",
        "hidden": 32,
        "horizon": 1,
        "mask_rate": 0.15,
        "loss": "mse",
        "lr": 0.001,
        "epochs": 20
    },
    {
        "name": "V3_H3_MSE",
        "hidden": 32,
        "horizon": 3,
        "mask_rate": 0.15,
        "loss": "mse",
        "lr": 0.001,
        "epochs": 20
    },
    {
        "name": "V4_H5_MSE",
        "hidden": 32,
        "horizon": 5,
        "mask_rate": 0.15,
        "loss": "mse",
        "lr": 0.001,
        "epochs": 20
    },
    {
        "name": "V5_H3_ROBUST",
        "hidden": 32,
        "horizon": 3,
        "mask_rate": 0.20,
        "loss": "smooth_l1",
        "lr": 0.001,
        "epochs": 20
    },
    {
        "name": "V6_H3_WIDE",
        "hidden": 64,
        "horizon": 3,
        "mask_rate": 0.15,
        "loss": "mse",
        "lr": 0.0005,
        "epochs": 25
    },
    {
        "name": "V7_H5_WIDE_ROBUST",
        "hidden": 64,
        "horizon": 5,
        "mask_rate": 0.20,
        "loss": "smooth_l1",
        "lr": 0.0005,
        "epochs": 25
    }
]

with open(
    OUT / "experiment_configurations.json",
    "w"
) as f:

    json.dump(configs, f, indent=2)


# ==================================================
# 7. TRAIN-ONLY STATISTICAL REFERENCE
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


train_features = telemetry_features(train)
val_features = telemetry_features(val)

center = np.median(
    train_features,
    axis=0
)

scale = np.maximum(
    np.quantile(train_features, 0.75, axis=0) -
    np.quantile(train_features, 0.25, axis=0),
    1e-4
)

train_dev = np.abs(
    (train_features - center) / scale
)

val_dev = np.abs(
    (val_features - center) / scale
)

train_level = train_dev[:, :3].mean(axis=1)
val_level = val_dev[:, :3].mean(axis=1)

train_stat = train_dev.mean(axis=1)
val_stat = val_dev.mean(axis=1)


def normalize(reference, values):

    q95 = max(
        float(np.quantile(reference, 0.95)),
        EPS
    )

    return np.log1p(
        np.maximum(values, 0) / q95
    )


level_norm = normalize(
    train_level,
    val_level
)

stat_norm = normalize(
    train_stat,
    val_stat
)

np.savez(
    OUT / "statistical_reference.npz",
    center=center,
    scale=scale,
    level_q95=np.quantile(train_level, 0.95),
    stat_q95=np.quantile(train_stat, 0.95)
)


# ==================================================
# 8. ARCHITECTURE INTEGRITY CHECK
# ==================================================

def verify_model(model, config):

    model.eval()

    h = config["horizon"]

    x = torch.as_tensor(
        train[:16],
        device=DEVICE
    )

    mask = torch.zeros_like(
        x[:, :-h],
        dtype=torch.bool
    )

    mask[:, 3:5, 0] = True

    with torch.inference_mode():

        a = model(x, mask)

        altered = x.clone()

        # Change forecast targets.

        altered[:, -h:] += 10.0

        # Change masked historical observations.

        altered[:, :-h] = torch.where(
            mask,
            altered[:, :-h] + 10.0,
            altered[:, :-h]
        )

        b = model(altered, mask)

        for key in a:

            assert torch.isfinite(a[key]).all()

            assert torch.allclose(
                a[key],
                b[key],
                atol=1e-6,
                rtol=1e-5
            ), f"Hidden input leakage: {key}"

        assert a["local"].shape == (16, h, 3)

        assert a["global"].shape == (16, h, 3)

        assert a["reconstruction"].shape == (
            16, 20-h, 3
        )


# ==================================================
# 9. TRAINING FUNCTION
# ==================================================

def train_model(config, folder):

    set_seed(SEED)

    model = AdvancedSatelliteDTAAD(
        hidden=config["hidden"],
        horizon=config["horizon"]
    ).to(DEVICE)

    verify_model(model, config)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train)),
        batch_size=BATCH,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=generator
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"],
        eta_min=config["lr"] * 0.1
    )

    history = []

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start_time = time.perf_counter()

    for epoch in range(
        1, config["epochs"] + 1
    ):

        model.train()

        running = 0.0
        count = 0

        for (batch,) in loader:

            batch = batch.to(
                DEVICE,
                non_blocking=True
            )

            context = batch[
                :, :-config["horizon"]
            ]

            mask = torch.rand_like(
                context
            ) < config["mask_rate"]

            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(
                batch,
                mask
            )

            loss = loss_function(
                batch,
                outputs,
                mask,
                config["horizon"],
                config["loss"]
            )

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True
            )

            optimizer.step()

            running += loss.item() * len(batch)
            count += len(batch)

        assert count == len(train)

        scheduler.step()

        mean_loss = running / count

        history.append({
            "epoch": epoch,
            "loss": mean_loss
        })

        if (
            epoch == 1 or
            epoch % 5 == 0 or
            epoch == config["epochs"]
        ):

            print(
                f"  Epoch {epoch:02d}/"
                f"{config['epochs']} "
                f"| Loss={mean_loss:.8f}",
                flush=True
            )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - start_time
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    model_path = folder / "model.pt"

    torch.save(
        model.state_dict(),
        model_path
    )

    pd.DataFrame(history).to_csv(
        folder / "training_history.csv",
        index=False
    )

    info = {
        **config,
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

    with open(
        folder / "training_summary.json",
        "w"
    ) as f:

        json.dump(info, f, indent=2)

    return model, info


# ==================================================
# 10. EXTRACT ANOMALY SCORE COMPONENTS
# ==================================================

error_names = [
    "forecast_mean",
    "forecast_max",
    "reconstruction_mean",
    "reconstruction_max",
    "masked_reconstruction_mean",
    "masked_reconstruction_max",
    "combined_mean",
    "combined_max",
    "channel_max"
]


def extract_errors(model, X, horizon):

    model.eval()

    collected = []

    with torch.inference_mode():

        for start in range(
            0, len(X), BATCH
        ):

            x = torch.as_tensor(
                X[start:start+BATCH],
                device=DEVICE,
                dtype=torch.float32
            )

            outputs = model(x)

            target = x[:, -horizon:]
            context = x[:, :-horizon]

            local = (
                outputs["local"] - target
            ).square()

            global_ = (
                outputs["global"] - target
            ).square()

            forecast = (
                local + global_
            ) / 2

            rec = (
                outputs["reconstruction"] -
                context
            ).square()

            # Deterministic masked reconstruction.
            # Every historical value is hidden once
            # across three inference passes.

            masked_error = torch.zeros_like(
                context
            )

            t = torch.arange(
                context.shape[1],
                device=DEVICE
            ).view(1, -1, 1)

            c = torch.arange(
                3,
                device=DEVICE
            ).view(1, 1, -1)

            for fold in range(3):

                mask = (
                    (t + c) % 3 == fold
                ).expand_as(context)

                masked_output = model(
                    x,
                    mask
                )

                error = (
                    masked_output["reconstruction"] -
                    context
                ).square()

                masked_error += error * mask

            fm = forecast.mean(dim=(1, 2))
            fx = forecast.amax(dim=(1, 2))

            rm = rec.mean(dim=(1, 2))
            rx = rec.amax(dim=(1, 2))

            mm = masked_error.mean(dim=(1, 2))
            mx = masked_error.amax(dim=(1, 2))

            channel = (
                forecast.mean(dim=1) +
                masked_error.mean(dim=1)
            ) / 2

            features = torch.stack([
                fm,
                fx,
                rm,
                rx,
                mm,
                mx,
                0.5 * fm + 0.5 * mm,
                torch.maximum(fx, mx),
                channel.max(dim=1).values
            ], dim=1)

            assert torch.isfinite(features).all()

            collected.append(
                features.cpu().numpy()
            )

    return np.concatenate(
        collected
    ).astype(np.float64)


# ==================================================
# 11. CANDIDATE SCORE GENERATION
# ==================================================

def build_candidates(train_errors, val_errors):

    candidates = {
        name: val_errors[:, i]
        for i, name in enumerate(error_names)
    }

    forecast_norm = normalize(
        train_errors[:, 0],
        val_errors[:, 0]
    )

    masked_norm = normalize(
        train_errors[:, 4],
        val_errors[:, 4]
    )

    max_norm = normalize(
        train_errors[:, 5],
        val_errors[:, 5]
    )

    candidates["normalized_mean"] = (
        forecast_norm + masked_norm
    ) / 2

    candidates["normalized_max"] = np.maximum(
        forecast_norm,
        max_norm
    )

    for w in [0.25, 0.50, 0.75]:

        tag = int(w * 100)

        candidates[f"hybrid_level_{tag}"] = (
            w * max_norm +
            (1-w) * level_norm
        )

        candidates[f"hybrid_stat_{tag}"] = (
            w * max_norm +
            (1-w) * stat_norm
        )

    return candidates


# ==================================================
# 12. THRESHOLD AND METRIC FUNCTIONS
# ==================================================

def threshold_for_recall(
    scores,
    mask,
    target=TARGET
):

    positive = np.sort(
        scores[mask]
    )[::-1]

    k = math.ceil(
        target * len(positive)
    )

    return float(
        positive[k-1]
    )


def evaluate(
    model_name,
    score_name,
    scores,
    policy
):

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

    pred = (
        scores >= threshold
    ).astype(int)

    fp = int(
        pred[labels == 0].sum()
    )

    tp = int(
        pred[labels != 0].sum()
    )

    result = {
        "model": model_name,
        "method": score_name,
        "method_type": (
            "Hybrid extension"
            if score_name.startswith("hybrid")
            else "Deep learning score"
        ),
        "policy": policy,
        "threshold": threshold,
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

    assert result["recall"] >= TARGET

    if policy == "classwise_80":

        assert min(
            result["operational_recall"],
            result["manipulation_recall"],
            result["replay_recall"]
        ) >= TARGET

    return result


# ==================================================
# 13. RETAIN PREVIOUS CONFIGURATIONS
# ==================================================

previous_results["model"] = "V1_existing"

all_results = previous_results.to_dict(
    orient="records"
)

training_summaries = []

score_store = {}

for name in previous_results["method"].unique():

    score_store[
        ("V1_existing", name)
    ] = previous_scores[name].to_numpy(
        dtype=np.float64
    )


# ==================================================
# 14. TRAIN AND EVALUATE ALL NEW MODELS
# ==================================================

experiment_start = time.perf_counter()

for i, config in enumerate(configs, 1):

    name = config["name"]

    folder = OUT / name
    folder.mkdir(exist_ok=True)

    print(
        f"\n========== MODEL {i}/{len(configs)} "
        f"| {name} =========="
    )

    model, info = train_model(
        config,
        folder
    )

    training_summaries.append(info)

    print(
        "Training completed:",
        round(info["training_seconds"], 2),
        "seconds"
    )

    print("Extracting training errors...")

    train_errors = extract_errors(
        model,
        train,
        config["horizon"]
    )

    print("Extracting validation errors...")

    _ = extract_errors(
        model,
        normal[:128],
        config["horizon"]
    )

    torch.cuda.synchronize()

    scoring_start = time.perf_counter()

    val_errors = np.concatenate([
        extract_errors(
            model,
            group,
            config["horizon"]
        )
        for group in groups
    ])

    torch.cuda.synchronize()

    scoring_seconds = (
        time.perf_counter() - scoring_start
    )

    info["component_extraction_seconds"] = (
        scoring_seconds
    )

    candidates = build_candidates(
        train_errors,
        val_errors
    )

    np.savez(
        folder / "training_score_reference.npz",
        error_names=np.array(error_names),
        error_q95=np.quantile(
            train_errors,
            0.95,
            axis=0
        )
    )

    model_results = []

    score_df = previous_scores[[
        "class_row",
        "label",
        "class_name",
        "start_ns",
        "end_ns",
        "event_id"
    ]].copy()

    for score_name, scores in candidates.items():

        assert len(scores) == len(val)
        assert np.isfinite(scores).all()

        score_store[
            (name, score_name)
        ] = scores

        score_df[score_name] = scores

        for policy in [
            "pooled_80",
            "classwise_80"
        ]:

            result = evaluate(
                name,
                score_name,
                scores,
                policy
            )

            model_results.append(result)
            all_results.append(result)

    model_df = pd.DataFrame(
        model_results
    )

    model_df.to_csv(
        folder / "score_comparison.csv",
        index=False
    )

    score_df.to_csv(
        folder / "validation_scores.csv",
        index=False
    )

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
            f"{policy}: "
            f"Score={best['method']} | "
            f"FPR={best['fpr']:.4f} | "
            f"Recall={best['recall']:.4f} | "
            f"Operational={best['operational_recall']:.4f}"
        )

    # Save cumulative results after each model.

    pd.DataFrame(all_results).to_csv(
        OUT / "all_experiment_results.csv",
        index=False
    )

    pd.DataFrame(training_summaries).to_csv(
        OUT / "training_comparison.csv",
        index=False
    )

    with open(
        folder / "training_summary.json",
        "w"
    ) as f:

        json.dump(info, f, indent=2)

    del model
    torch.cuda.empty_cache()


# ==================================================
# 15. SELECT BEST CONFIGURATIONS
# ==================================================

results = pd.DataFrame(all_results)

pooled = results[
    results["policy"] == "pooled_80"
].sort_values(
    ["fpr", "f1"],
    ascending=[True, False]
)

balanced = results[
    results["policy"] == "classwise_80"
].sort_values(
    ["fpr", "f1"],
    ascending=[True, False]
)

# Statistical-only methods remain diagnostics.
# They cannot be selected as deep learning models.

pooled_eligible = pooled[
    pooled["method_type"] != "Statistical baseline"
]

balanced_eligible = balanced[
    balanced["method_type"] != "Statistical baseline"
]

best_pooled = pooled_eligible.iloc[0]
best_balanced = balanced_eligible.iloc[0]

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

print("\n========== TOP POOLED RESULTS ==========")

print(
    pooled_eligible[cols].head(10).to_string(
        index=False
    )
)

print("\n========== TOP CLASSWISE RESULTS ==========")

print(
    balanced_eligible[cols].head(10).to_string(
        index=False
    )
)


# ==================================================
# 16. SAVE SELECTED SCORES FOR ADAPTIVE PHASE
# ==================================================

selected = {
    "best_pooled": best_pooled,
    "best_classwise": best_balanced,
    "best_dl_pooled": best_dl_pooled,
    "best_dl_classwise": best_dl_balanced,
    "best_hybrid_pooled": best_hybrid_pooled,
    "best_hybrid_classwise": best_hybrid_balanced
}

selected_df = previous_scores[[
    "class_row",
    "label",
    "class_name",
    "start_ns",
    "end_ns",
    "event_id"
]].copy()

selected_df["binary_label"] = binary

for tag, row in selected.items():

    key = (
        row["model"],
        row["method"]
    )

    selected_df[tag] = score_store[key]

selected_df.to_csv(
    OUT / "selected_validation_scores.csv",
    index=False
)


# ==================================================
# 17. GENERATE COMPARISON GRAPHS
# ==================================================

original = results[
    (results["model"] == "V1_existing") &
    (results["method"] == "original") &
    (results["policy"] == "pooled_80")
].iloc[0]

previous_best = results[
    (results["model"] == "V1_existing") &
    (results["method"] == "reconstruction_max") &
    (results["policy"] == "pooled_80")
].iloc[0]

comparison = pd.DataFrame([
    original,
    previous_best,
    best_dl_pooled,
    best_pooled,
    best_dl_balanced,
    best_balanced
])

comparison["configuration"] = [
    "Original V1",
    "Previous optimized",
    "Best pure DL pooled",
    "Best overall pooled",
    "Best pure DL classwise",
    "Best overall classwise"
]

comparison.to_csv(
    OUT / "final_selected_comparison.csv",
    index=False
)

metric_cols = [
    "precision",
    "recall",
    "f1",
    "fpr"
]

ax = comparison.set_index(
    "configuration"
)[metric_cols].mul(100).plot(
    kind="bar",
    figsize=(15, 7),
    rot=20
)

ax.set_ylabel("Percentage (%)")

ax.set_title(
    "DTAAD-Inspired Architecture and "
    "Scoring Optimization"
)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "01_overall_performance_comparison.png",
    dpi=300
)

plt.close()

class_cols = [
    "operational_recall",
    "manipulation_recall",
    "replay_recall"
]

ax = comparison.set_index(
    "configuration"
)[class_cols].mul(100).plot(
    kind="bar",
    figsize=(15, 7),
    rot=20
)

ax.set_ylabel("Recall (%)")

ax.axhline(
    80,
    color="red",
    linestyle="--",
    label="80% target"
)

ax.set_ylim(0, 110)

ax.set_title(
    "Classwise Detection Performance"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "02_classwise_detection_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 18. MODEL-WISE BEST FPR GRAPH
# ==================================================

model_pooled = pooled_eligible.groupby(
    "model"
)["fpr"].min()

model_balanced = balanced_eligible.groupby(
    "model"
)["fpr"].min()

plot_df = pd.DataFrame({
    "Pooled recall >= 80%": model_pooled,
    "Each class recall >= 80%": model_balanced
})

ax = plot_df.mul(100).plot(
    kind="bar",
    figsize=(14, 7),
    rot=25
)

ax.set_ylabel("Minimum FPR (%)")

ax.set_title(
    "Architecture Configuration Comparison"
)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "03_architecture_fpr_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 19. FINAL SUMMARY
# ==================================================

summary = {
    "new_models_trained": len(configs),
    "total_evaluated_configurations": len(results),
    "total_experiment_seconds": (
        time.perf_counter() - experiment_start
    ),
    "original_dtaad_reproduction": False,
    "training_seed": SEED,
    "test_data_used": False,
    "selection_split": "validation"
}

for tag, row in selected.items():

    summary[tag] = json.loads(
        row.to_json()
    )

with open(
    OUT / "advanced_optimization_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=2)

print("\n========== FINAL OPTIMIZATION SUMMARY ==========")

print(
    json.dumps(
        summary,
        indent=2
    )
)

print("\nResults saved:", OUT)

print("\nPHASE_11A6_ADVANCED_OPTIMIZATION_COMPLETED")

print("Previous models preserved.")
print("Original datasets unchanged.")
print("Test data untouched.")
