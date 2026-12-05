# ============================================================
# PHASE 10A.2c - PARALLEL ISOLATION FOREST SEARCH
#
# What this script does:
#   1. Tries many Isolation Forest settings (a "grid").
#   2. Trains them IN PARALLEL on all CPU cores (joblib).
#   3. Times serial vs parallel and prints the speedup.
#   4. Picks the setting with the lowest false-positive rate
#      at recall >= 80% on VALIDATION data (same rule as 10A2b).
#
# Original scripts and results are not changed.
# Test data is not used.
# ============================================================

import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OUT = R / "phase10a" / "parallel_tuning"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MIN_RECALL = 0.80
CORES = os.cpu_count()
print("CPU cores:", CORES)


# ---------- 1. Load data (same files as 10A2b) ----------

def load(path):
    return np.load(path)["X"].astype(np.float32)

train = load(R / "phase9a1/train_normal.npz")
normal = load(R / "phase9a1/validation_normal.npz")
operational = load(R / "phase9c/validation_official_anomalies.npz")
attacks = np.load(R / "phase9b/validation_attacks.npz")
manipulation = attacks["X"][attacks["y"] == 2]
replay = attacks["X"][attacks["y"] == 3]

val = np.concatenate([normal, operational, manipulation, replay])

# label: 0 normal, 1 operational, 2 manipulation, 3 replay
label = np.concatenate([
    np.full(len(normal), 0),
    np.full(len(operational), 1),
    np.full(len(manipulation), 2),
    np.full(len(replay), 3),
])
is_anomaly = (label != 0).astype(int)


# ---------- 2. Two feature sets ----------
# "raw"       = the 60 values of each window (20 steps x 3 channels)
# "raw+stats" = raw + 5 simple statistics per channel (15 more)

def add_stats(X):
    stats = [X.mean(axis=1), X.std(axis=1), X.min(axis=1),
             X.max(axis=1), X[:, -1] - X[:, 0]]
    return np.hstack([X.reshape(len(X), -1)] + stats)

features = {
    "raw": (train.reshape(len(train), -1), val.reshape(len(val), -1)),
    "raw+stats": (add_stats(train), add_stats(val)),
}


# ---------- 3. Train and score ONE setting ----------

def run_one(feature_set, trees, samples, max_feat):
    X_train, X_val = features[feature_set]
    start = time.perf_counter()

    model = IsolationForest(
        n_estimators=trees,
        max_samples=min(samples, len(X_train)),
        max_features=max_feat,
        random_state=SEED,
        n_jobs=1,  # 1 core per model; parallelism is across models
    )
    model.fit(X_train)
    score = -model.score_samples(X_val)  # higher = more anomalous

    # lowest FPR among thresholds that reach recall >= 80%
    fpr, recall, _ = roc_curve(is_anomaly, score, drop_intermediate=False)
    best = np.argmin(np.where(recall >= MIN_RECALL, fpr, np.inf))

    return {
        "features": feature_set, "trees": trees,
        "samples": samples, "max_features": max_feat,
        "recall": recall[best], "fpr": fpr[best],
        "roc_auc": roc_auc_score(is_anomaly, score),
        "seconds": time.perf_counter() - start,
    }


# ---------- 4. The grid of settings ----------

grid = []
for f in ["raw", "raw+stats"]:
    for trees in [500, 1000]:
        for samples in [4096, 8192, 18947]:
            for max_feat in [0.25, 0.5, 0.75]:
                grid.append((f, trees, samples, max_feat))
print("Settings to try:", len(grid))


# ---------- 5. Serial vs parallel on the first 6 settings ----------

subset = grid[:6]

t = time.perf_counter()
serial = [run_one(*g) for g in subset]
serial_time = time.perf_counter() - t

t = time.perf_counter()
parallel = Parallel(n_jobs=-1)(delayed(run_one)(*g) for g in subset)
parallel_time = time.perf_counter() - t

speedup = serial_time / parallel_time
same = all(s["fpr"] == p["fpr"] for s, p in zip(serial, parallel))

print("\n===== SERIAL VS PARALLEL =====")
print(f"Serial:   {serial_time:.1f} s")
print(f"Parallel: {parallel_time:.1f} s  ({CORES} cores)")
print(f"Speedup:  {speedup:.2f}x   Efficiency: {speedup / CORES:.2f}")
print("Same results:", same)

pd.DataFrame([{
    "settings": len(subset), "cores": CORES,
    "serial_s": serial_time, "parallel_s": parallel_time,
    "speedup": speedup, "efficiency": speedup / CORES, "same_results": same,
}]).to_csv(OUT / "parallel_benchmark.csv", index=False)


# ---------- 6. Run the remaining settings in parallel ----------

rest = Parallel(n_jobs=-1)(delayed(run_one)(*g) for g in grid[6:])
results = pd.DataFrame(parallel + rest).sort_values(["fpr", "recall"],
                                                    ascending=[True, False])
results.to_csv(OUT / "search_results.csv", index=False)

print("\n===== TOP 5 SETTINGS (validation) =====")
print(results.head(5).round(4).to_string(index=False))


# ---------- 7. Save the best model and compare with 10A2b ----------

b = results.iloc[0]
X_train, _ = features[b["features"]]
best_model = IsolationForest(
    n_estimators=int(b["trees"]),
    max_samples=min(int(b["samples"]), len(X_train)),
    max_features=float(b["max_features"]),
    random_state=SEED, n_jobs=-1,
).fit(X_train)
joblib.dump(best_model, OUT / "best_isolation_forest.joblib")

old = json.loads((R / "phase10a/tuning/best_configuration.json").read_text())
summary = {
    "best_setting": {k: (v.item() if hasattr(v, "item") else v)
                     for k, v in b.items()},
    "fpr_10A2_baseline": old["original_fpr"],
    "fpr_10A2b_tuned": old["fpr"],
    "fpr_10A2c_parallel_search": float(b["fpr"]),
    "test_data_used": False,
}
(OUT / "best_configuration.json").write_text(json.dumps(summary, indent=2))

print("\n===== FPR AT 80% RECALL (validation) =====")
print(f"10A2  baseline:        {old['original_fpr']:.3f}")
print(f"10A2b tuned:           {old['fpr']:.3f}")
print(f"10A2c parallel search: {b['fpr']:.3f}")
print("\nSaved to:", OUT)
