
"""
Phase 10A.1
Isolation Forest reference baseline training.

Training uses normal candidates only.
Validation and test data are not used for fitting.
"""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import sklearn
import joblib

from sklearn.ensemble import IsolationForest


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

DATA_DIR = RESULTS / "phase9a1"
OUT = RESULTS / "phase10a"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_ESTIMATORS = 200
SEQ_LEN = 20
N_CHANNELS = 3

print("\n========== PHASE 10A.1 START ==========")

# 1. Load normal training data only

train_path = DATA_DIR / "train_normal.npz"

with np.load(train_path, allow_pickle=False) as data:
    X_train = data["X"]

print("Original training shape:", X_train.shape)

# 2. Validate training data

assert X_train.shape == (18947, 20, 3)
assert np.isfinite(X_train).all()

# 3. Flatten each telemetry window

X_train_flat = X_train.reshape(
    len(X_train), SEQ_LEN * N_CHANNELS
)

print("Flattened training shape:", X_train_flat.shape)

# 4. Initialize Isolation Forest

model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples="auto",
    contamination="auto",
    max_features=1.0,
    random_state=SEED,
    n_jobs=-1
)

# 5. Train model

print("\nTraining Isolation Forest...")

start = perf_counter()

model.fit(X_train_flat)

training_time = perf_counter() - start

print("Training completed.")
print(f"Training time: {training_time:.4f} seconds")

# 6. Generate training anomaly scores
# Higher score means more anomalous.

scores = -model.score_samples(X_train_flat)

assert np.isfinite(scores).all()

# 7. Save trained model

model_path = OUT / "isolation_forest_seed42.joblib"

joblib.dump(model, model_path)

# 8. Save training scores

pd.DataFrame({
    "source_row": np.arange(len(scores)),
    "anomaly_score": scores
}).to_csv(
    OUT / "train_normal_scores.csv",
    index=False
)

# 9. Save experiment configuration

config = {
    "phase": "10A.1",
    "algorithm": "Isolation Forest",
    "role": "simple_reference_baseline",
    "seed": SEED,
    "n_estimators": N_ESTIMATORS,
    "training_samples": len(X_train),
    "input_shape": list(X_train.shape),
    "flattened_features": 60,
    "channels": [
        "channel_14",
        "channel_21",
        "channel_29"
    ],
    "training_time_seconds": training_time,
    "model_size_bytes": model_path.stat().st_size,
    "score_min": float(scores.min()),
    "score_max": float(scores.max()),
    "score_mean": float(scores.mean()),
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "sklearn_version": sklearn.__version__,
    "joblib_version": joblib.__version__,
    "model_parameters": model.get_params(),
    "threshold_selected": False,
    "validation_used_for_training": False,
    "test_used_for_training": False
}

(OUT / "training_config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

# 10. Print summary

print("\n========== TRAINING SUMMARY ==========")

print("Training samples:", len(X_train))
print("Features per sample:", X_train_flat.shape[1])
print("Number of trees:", len(model.estimators_))
print("Random seed:", SEED)

print(f"Minimum anomaly score: {scores.min():.6f}")
print(f"Maximum anomaly score: {scores.max():.6f}")
print(f"Mean anomaly score: {scores.mean():.6f}")

print("Model size (bytes):", model_path.stat().st_size)
print("Model saved:", model_path)
print("Output directory:", OUT)

print("\nPHASE_10A1_TRAINING_PASSED")
print("Threshold calibration and evaluation pending.")
