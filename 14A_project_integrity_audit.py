
from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import subprocess
import platform
import json
import sys

import numpy as np
import pandas as pd


# ==================================================
# PHASE 14A: PROJECT INTEGRITY AUDIT
# ==================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "phase14a" / datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)
OUTPUT.mkdir(parents=True, exist_ok=False)

SPLITS = ["train", "validation", "test"]
NS = 1_000_000_000

checks = []


def record(name, passed, details=""):
    status = "PASS" if passed else "FAIL"

    checks.append({
        "check": name,
        "status": status,
        "details": str(details)
    })

    print(f"[{status}] {name}: {details}")


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


print("\n" + "=" * 65)
print("PHASE 14A - PROJECT INTEGRITY AUDIT")
print("=" * 65)


# --------------------------------------------------
# 1. REUSE EXISTING INDEPENDENT AUDIT
# --------------------------------------------------

print("\n1. Existing Phase 9D.1 audit")

audit = subprocess.run(
    [
        sys.executable,
        str(ROOT / "09D1_audit_integration_manifest.py")
    ],
    cwd=ROOT,
    capture_output=True,
    text=True
)

audit_log = audit.stdout + "\n" + audit.stderr

(OUTPUT / "phase9d1_audit_log.txt").write_text(
    audit_log, encoding="utf-8"
)

record(
    "Phase 9D.1 independent audit",
    audit.returncode == 0
    and "PHASE_9D1_INDEPENDENT_AUDIT_PASSED" in audit.stdout,
    f"Return code: {audit.returncode}"
)

if audit.returncode != 0:
    print(audit_log)


# --------------------------------------------------
# 2. VERIFY SAVED AUDIT SUMMARIES
# --------------------------------------------------

print("\n2. Previous audit summaries")

source = read_json(
    RESULTS / "phase9a3/source_audit_summary.json"
)

attack = read_json(
    RESULTS / "phase9b1/attack_integrity_summary.json"
)

record(
    "Saved sampled source audit",
    source["status"] == "SAMPLED_SOURCE_AUDIT_PASSED"
    and all(
        source[k] == 0 for k in [
            "future_source_count",
            "stale_source_count",
            "value_mismatch_count",
            "missing_source_count"
        ]
    ),
    f"Audited values: {source['audited_values']}"
)

record(
    "Saved attack integrity audit",
    attack["status"] == "ATTACK_INTEGRITY_PASSED"
    and attack["total_errors"] == 0
    and attack["total_samples_checked"] == 2700,
    f"Errors: {attack['total_errors']}"
)


# --------------------------------------------------
# 3. CROSS-SPLIT TEMPORAL SEPARATION
# --------------------------------------------------

print("\n3. Chronological separation")

manifest = pd.read_csv(
    RESULTS / "phase9d/master_manifest.csv",
    dtype={
        "start_ns": "string",
        "end_ns": "string",
        "event_id": "string"
    }
)

for col in ["start_ns", "end_ns"]:
    manifest[col] = manifest[col].map(int).astype("int64")

split_ranges = []

for split in SPLITS:
    rows = manifest[manifest["split"] == split]

    split_ranges.append({
        "split": split,
        "start_ns": int(rows["start_ns"].min()),
        "end_ns": int(rows["end_ns"].max()),
        "windows": len(rows)
    })

for first, second in zip(split_ranges, split_ranges[1:]):

    gap_seconds = (
        second["start_ns"] - first["end_ns"]
    ) / NS

    record(
        f"{first['split']} -> {second['split']} separation",
        gap_seconds >= 6 * 3600,
        f"Gap: {gap_seconds / 3600:.3f} hours"
    )

pd.DataFrame(split_ranges).to_csv(
    OUTPUT / "split_ranges.csv", index=False
)


# --------------------------------------------------
# 4. OPERATIONAL EVENT SEPARATION
# --------------------------------------------------

print("\n4. Operational event leakage")

event_sets = {}

for split in SPLITS:

    rows = manifest[
        (manifest["split"] == split)
        & (manifest["label"] == 1)
    ]

    record(
        f"{split} event IDs present",
        rows["event_id"].notna().all(),
        f"Unique events: {rows['event_id'].nunique()}"
    )

    event_sets[split] = set(
        rows["event_id"].dropna()
    )

for a, b in combinations(SPLITS, 2):

    overlap = event_sets[a] & event_sets[b]

    record(
        f"Event overlap: {a} vs {b}",
        len(overlap) == 0,
        f"Shared events: {len(overlap)}"
    )


# --------------------------------------------------
# 5. EXACT TELEMETRY DUPLICATE SCREENING
# --------------------------------------------------

print("\n5. Cross-split exact duplicate screening")

fingerprints = {}

for split in SPLITS:

    hashes = set()
    rows = manifest[manifest["split"] == split]

    for source_path, group in rows.groupby("source_npz"):

        path = RESULTS / source_path

        with np.load(path, allow_pickle=False) as data:

            X = data["X"]

            for idx in group["source_row"]:

                window = np.ascontiguousarray(
                    X[int(idx)], dtype="<f8"
                )

                # Normalize signed zero.
                window[window == 0] = 0

                digest = hashlib.sha256(
                    window.tobytes()
                ).hexdigest()

                hashes.add(digest)

    fingerprints[split] = hashes

    print(
        f"{split}: {len(rows):,} windows, "
        f"{len(hashes):,} unique fingerprints"
    )

duplicate_results = []

for a, b in combinations(SPLITS, 2):

    shared = fingerprints[a] & fingerprints[b]

    duplicate_results.append({
        "split_a": a,
        "split_b": b,
        "shared_unique_fingerprints": len(shared)
    })

    print(
        f"[REVIEW] {a} vs {b}: "
        f"{len(shared)} shared fingerprints"
    )

pd.DataFrame(duplicate_results).to_csv(
    OUTPUT / "cross_split_duplicates.csv",
    index=False
)


# --------------------------------------------------
# 6. MODEL CHECKPOINT FINGERPRINTING
# --------------------------------------------------

print("\n6. Selected model files")

model_paths = {
    "Isolation Forest baseline":
        "phase10a/isolation_forest_seed42.joblib",

    "Isolation Forest optimized candidate":
        "phase10a/temporal_features/best_isolation_forest.joblib",

    "DTAAD-inspired":
        "phase11a/advanced_optimization/V4_H5_MSE/model.pt",

    "PatchAD-inspired":
        "phase11b/training_optimization/P5_DENOISING/model.pt",

    "XGBoost":
        "phase12a/best_classifier.json"
}

model_inventory = []

for name, relative_path in model_paths.items():

    path = RESULTS / relative_path

    exists = path.is_file() and path.stat().st_size > 0

    record(
        f"{name} file availability",
        exists,
        relative_path
    )

    if exists:

        model_inventory.append({
            "model": name,
            "path": relative_path,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)
        })

pd.DataFrame(model_inventory).to_csv(
    OUTPUT / "model_checkpoint_inventory.csv",
    index=False
)


# --------------------------------------------------
# 7. MODEL SELECTION METADATA
# --------------------------------------------------

print("\n7. Model selection metadata")

metadata_files = [
    "phase11_comparative_evaluation/comparative_summary.json",
    "phase12a/classification_summary.json"
]

for relative_path in metadata_files:

    config = read_json(RESULTS / relative_path)

    record(
        f"{config['phase']} declared test exclusion",
        config.get("test_data_used") is False,
        "Metadata check only; code verification pending"
    )


# --------------------------------------------------
# 8. DATASET FILE FINGERPRINTS
# --------------------------------------------------

print("\n8. Dataset fingerprint inventory")

dataset_paths = {
    "phase9d/master_manifest.csv",
    "phase9d/paired_normal_controls.csv",
    "phase9d/config.json",
    "phase9d/split_summary.csv",
    "phase9a1/config.json"
}

dataset_paths.update(
    manifest["source_npz"].unique().tolist()
)

dataset_inventory = []

for relative_path in sorted(dataset_paths):

    path = RESULTS / relative_path

    if path.is_file():

        dataset_inventory.append({
            "path": relative_path,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)
        })

    else:
        record("Dataset file missing", False, relative_path)

pd.DataFrame(dataset_inventory).to_csv(
    OUTPUT / "dataset_fingerprints.csv",
    index=False
)


# --------------------------------------------------
# 9. ENVIRONMENT INVENTORY
# --------------------------------------------------

print("\n9. Python environment inventory")

packages = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
    "xgboost",
    "joblib",
    "matplotlib",
    "pip",
    "pip-audit"
]

versions = {}

for package in packages:

    try:
        versions[package] = metadata.version(package)

    except metadata.PackageNotFoundError:
        versions[package] = "NOT INSTALLED"

    print(f"{package}: {versions[package]}")

environment = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "packages": versions
}

(OUTPUT / "environment_inventory.json").write_text(
    json.dumps(environment, indent=2),
    encoding="utf-8"
)


# --------------------------------------------------
# 10. FINAL AUDIT SUMMARY
# --------------------------------------------------

passed = sum(c["status"] == "PASS" for c in checks)
failed = sum(c["status"] == "FAIL" for c in checks)

duplicates_found = any(
    row["shared_unique_fingerprints"] > 0
    for row in duplicate_results
)

if failed:
    status = "FAIL"
elif duplicates_found:
    status = "REVIEW_REQUIRED"
else:
    status = "PRELIMINARY_AUDIT_PASSED"

summary = {
    "phase": "14A",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "status": status,
    "checks_passed": passed,
    "checks_failed": failed,
    "duplicate_screening": duplicate_results,
    "model_training_performed": False,
    "test_model_evaluation_performed": False,
    "existing_files_modified": False,
    "limitations": [
        "Source provenance audit is sampled.",
        "Normal-candidate purity is not established.",
        "Exact duplicate values do not alone prove leakage.",
        "Near-duplicate windows are not assessed.",
        "Saved metadata does not prove test exclusion.",
        "Hashes establish a new integrity baseline.",
        "Checkpoint loading is not verified.",
        "Library vulnerabilities are not assessed.",
        "Attack realism is not established."
    ]
}

pd.DataFrame(checks).to_csv(
    OUTPUT / "audit_checks.csv",
    index=False
)

(OUTPUT / "project_integrity_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("PHASE 14A AUDIT SUMMARY")
print("=" * 65)
print(f"Checks passed : {passed}")
print(f"Checks failed : {failed}")
print(f"Status        : {status}")
print(f"Results saved : {OUTPUT}")
print("=" * 65)
