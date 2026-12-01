
"""
Phase 11A.3
GPU training of the independently implemented
DTAAD-inspired satellite telemetry prototype.

Normal-only training.
No validation or test data used for weight updates.
"""

from pathlib import Path
import importlib
import json
import time
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------
# 1. Import existing verified architecture
# --------------------------------------------------

architecture = importlib.import_module(
    "11A2_dtaad_model"
)

SatelliteDTAAD = architecture.SatelliteDTAAD
compute_loss = architecture.compute_loss
anomaly_score = architecture.anomaly_score


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results"

OUT = RESULTS / "phase11a" / "training_seed42"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

assert torch.cuda.is_available(), "CUDA unavailable"

torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda")

print("\n========== PHASE 11A.3 ==========")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)


# --------------------------------------------------
# 3. Load verified normal training data
# --------------------------------------------------

with np.load(
    RESULTS / "phase9a1/train_normal.npz"
) as d:

    X = d["X"].astype(
        np.float32,
        copy=False
    )

assert X.shape == (18947, 20, 3)
assert np.isfinite(X).all()

print("Training dataset:", X.shape)

dataset = TensorDataset(
    torch.from_numpy(X)
)

generator = torch.Generator()
generator.manual_seed(SEED)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    generator=generator,
    drop_last=False
)


# --------------------------------------------------
# 4. Initialize model and optimizer
# --------------------------------------------------

model = SatelliteDTAAD(
    channels=3,
    hidden_dim=32,
    heads=4
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

assert parameter_count == 37865

print("Trainable parameters:", parameter_count)
print("Batches per epoch:", len(loader))
print("Epochs:", EPOCHS)

torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------
# 5. GPU training
# --------------------------------------------------

history = []

torch.cuda.synchronize()
training_start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):

    model.train()

    torch.cuda.synchronize()
    epoch_start = time.perf_counter()

    running_loss = 0.0
    samples_seen = 0

    for (batch,) in loader:

        batch = batch.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(batch)

        loss = compute_loss(
            batch,
            outputs
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss detected"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        running_loss += (
            loss.item() * len(batch)
        )

        samples_seen += len(batch)

    assert samples_seen == len(X)

    epoch_loss = (
        running_loss / samples_seen
    )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - epoch_start
    )

    history.append({
        "epoch": epoch,
        "training_loss": epoch_loss,
        "epoch_seconds": elapsed,
        "samples_seen": samples_seen
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Loss: {epoch_loss:.8f} | "
        f"Time: {elapsed:.2f} sec",
        flush=True
    )

    pd.DataFrame(history).to_csv(
        OUT / "training_history.csv",
        index=False
    )

    # Save recovery checkpoint every five epochs

    if epoch % 5 == 0:

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_loss": epoch_loss
        }, OUT / f"checkpoint_epoch_{epoch:02d}.pt")


torch.cuda.synchronize()

training_seconds = (
    time.perf_counter() - training_start
)

peak_gpu_memory_mb = (
    torch.cuda.max_memory_allocated()
    / 1024**2
)


# --------------------------------------------------
# 6. Save final trained model
# --------------------------------------------------

model_path = OUT / "dtaad_prototype_seed42.pt"

torch.save(
    model.state_dict(),
    model_path
)

print("\nModel saved:", model_path)


# --------------------------------------------------
# 7. Generate normal training anomaly scores
# --------------------------------------------------

model.eval()

score_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

all_scores = []

with torch.inference_mode():

    for (batch,) in score_loader:

        batch = batch.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(batch)

        scores = anomaly_score(
            batch,
            outputs
        )

        assert torch.isfinite(scores).all()

        all_scores.append(
            scores.cpu().numpy()
        )

scores = np.concatenate(all_scores)

assert scores.shape == (18947,)
assert np.isfinite(scores).all()
assert (scores >= 0).all()

pd.DataFrame({
    "class_row": np.arange(len(scores)),
    "anomaly_score": scores
}).to_csv(
    OUT / "train_normal_scores.csv",
    index=False
)


# --------------------------------------------------
# 8. Training loss graph
# --------------------------------------------------

history_df = pd.DataFrame(history)

plt.figure(figsize=(11, 6))

plt.plot(
    history_df["epoch"],
    history_df["training_loss"],
    marker="o",
    linewidth=2,
    color="steelblue"
)

plt.xlabel("Training epoch")
plt.ylabel("Mean training loss")

plt.title(
    "DTAAD-Inspired Model Training Loss\n"
    "ESA-AD Mission 1 - Normal Telemetry"
)

plt.xticks(range(1, EPOCHS + 1))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "01_training_loss_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. Training anomaly score distribution
# --------------------------------------------------

plt.figure(figsize=(11, 6))

plt.hist(
    scores,
    bins=80,
    color="steelblue",
    alpha=0.8
)

plt.xlabel("Anomaly score")
plt.ylabel("Number of normal training windows")

plt.title(
    "Normal Telemetry Anomaly Score Distribution"
)

plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "02_train_score_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. Save training configuration and summary
# --------------------------------------------------

summary = {
    "model": "Independent DTAAD-inspired prototype",
    "exact_original_reproduction": False,
    "training_windows": len(X),
    "window_size": 20,
    "channels": 3,
    "hidden_dim": 32,
    "attention_heads": 4,
    "trainable_parameters": parameter_count,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "optimizer": "AdamW",
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "gradient_clip": 1.0,
    "seed": SEED,
    "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0),
    "pytorch_version": torch.__version__,
    "first_epoch_loss": history[0]["training_loss"],
    "final_epoch_loss": history[-1]["training_loss"],
    "training_seconds": training_seconds,
    "peak_gpu_memory_mb": peak_gpu_memory_mb,
    "model_size_bytes": model_path.stat().st_size,
    "train_score_min": float(scores.min()),
    "train_score_max": float(scores.max()),
    "train_score_mean": float(scores.mean()),
    "train_score_median": float(np.median(scores)),
    "train_score_q95": float(np.quantile(scores, 0.95)),
    "train_score_q99": float(np.quantile(scores, 0.99)),
    "validation_data_used": False,
    "test_data_used": False
}

with open(
    OUT / "training_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\n========== TRAINING SUMMARY ==========")

print(
    json.dumps(
        summary,
        indent=2
    )
)

print("\nResults saved to:", OUT)

print("\nPHASE_11A3_TRAINING_COMPLETED")
print("Normal-only training completed.")
print("Validation data untouched.")
print("Test data untouched.")
