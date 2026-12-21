"""Provisional Phase 15B fixed-policy analysis from existing validation caches.

No PyTorch, GPU, training, test access, or overwriting existing results.
The Smart App Control GPU replay blocker remains unresolved. This is not a
recovery PASS: compare the corrected scores and a common-window substitution
of the archived baseline scores, leaving all new-window and other feature
scores unchanged. The analysis is exploratory until targeted replay passes.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
KEY = ["kind", "event", "partition", "offset"]
META = ["kind", "event", "partition", "start_ns", "end_ns", "offset", "onset_ns"]
SCORE_COLS = ["DTAAD", "PatchAD", "DTAAD_forecast_max", "DTAAD_masked_max",
              "DTAAD_max_fusion", "PatchAD_recent_fusion", "PatchAD_max_fusion",
              "PatchAD_reconstruction_max", "stat_shift", "stat_level"]
INV = ["kind", "event", "partition", "onset_ns"]
TARGETS = (.01, .03, .05, .10, .15, .20)
STEP = 90_000_000_000
OUT = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_csv(path, columns, numeric_int):
    dtypes = {c: "string" for c in ["kind", "event", "partition"]}
    dtypes.update({c: "int64" for c in numeric_int})
    frame = pd.read_csv(path, dtype=dtypes)
    require(set(columns).issubset(frame.columns), f"{path.name}: missing required columns")
    frame = frame[columns].copy()
    require(not frame.isna().any().any(), f"{path.name}: missing data")
    return frame


def empirical_rank(ref, values):
    ref = np.sort(np.asarray(ref, dtype=float))
    return (np.searchsorted(ref, values, side="right") + .5) / (len(ref) + 1)


def validate_bank(bank, score_columns, name):
    require(len(bank) > 0, f"{name}: empty score bank")
    require(not bank.duplicated(KEY).any(), f"{name}: duplicate cache keys")
    require(bank.kind.isin(["normal", "operational", "manipulation", "replay"]).all(),
            f"{name}: invalid scenario")
    require(bank.partition.isin(["calibration", "evaluation"]).all(),
            f"{name}: invalid partition")
    require(np.isfinite(bank[score_columns].to_numpy(dtype=float)).all(),
            f"{name}: nonfinite scores")
    require(((bank.end_ns - bank.start_ns) == 19 * STEP).all(),
            f"{name}: invalid window duration")
    require(bank.offset.ge(0).all(), f"{name}: negative window offset")
    require(bank.loc[bank.kind.eq("normal"), "onset_ns"].eq(0).all(),
            f"{name}: invalid normal onset")
    print(f"[PASS] {name}: {len(bank):,} valid score rows", flush=True)


def verify_cache(cache):
    paths = {
        "new_scores": cache / "rolling_score_bank.csv",
        "new_inventory": cache / "event_inventory.csv",
        "statistical_reference": cache / "statistical_reference.npz",
        "old_scores": R / "phase13c" / "rolling_scores.csv",
        "old_inventory": R / "phase13c" / "event_inventory.csv",
    }
    for name, f in paths.items():
        require(f.is_file() and f.stat().st_size > 0, f"Missing or empty {name}: {f}")
    fingerprints = {name: sha256(path) for name, path in paths.items()}
    ints = ["start_ns", "end_ns", "offset", "onset_ns"]
    scores = load_csv(paths["new_scores"], META + SCORE_COLS, ints)
    old = load_csv(paths["old_scores"], META + ["DTAAD", "PatchAD"], ints)
    ev = load_csv(paths["new_inventory"], INV, ["onset_ns"])
    prior_ev = load_csv(paths["old_inventory"], INV, ["onset_ns"])
    validate_bank(old, ["DTAAD", "PatchAD"], "Phase 13C")
    validate_bank(scores, SCORE_COLS, "Phase 15B")
    with np.load(paths["statistical_reference"], allow_pickle=False) as z:
        for name, length in [("shift_center", 9), ("shift_scale", 9),
                             ("level_center", 15), ("level_scale", 15)]:
            require(name in z and z[name].shape == (length,) and np.isfinite(z[name]).all(),
                    f"Invalid statistical reference: {name}")
            if name.endswith("scale"):
                require((z[name] > 0).all(), f"Invalid scale: {name}")
    print("[PASS] Statistical reference structure", flush=True)
    # Normalize string and integer types when loading both inventories. Compare
    # complete values, not an in-memory object/string dtype from the old script.
    require(not ev.duplicated(INV[:3]).any(), "Duplicate new events")
    require(not prior_ev.duplicated(INV[:3]).any(), "Duplicate old events")
    require(ev.kind.isin(["operational", "manipulation", "replay"]).all(),
            "Invalid inventory kind")
    require(ev.partition.isin(["calibration", "evaluation"]).all(), "Invalid inventory partition")
    event_diff = prior_ev.merge(ev, on=INV, how="outer", indicator=True, validate="one_to_one")
    bad = event_diff[event_diff._merge.ne("both")]
    require(bad.empty, f"Event inventory changed: {len(bad)} mismatched rows; first rows: "
            + bad.head(5).to_string(index=False))
    mapped = scores[scores.kind.ne("normal")][INV].drop_duplicates()
    require(mapped.merge(ev, on=INV, how="left", indicator=True)._merge.eq("both").all(),
            "Score rows contain unregistered event or onset")
    inventory = ev[ev.partition.eq("evaluation")].copy()
    require(not inventory.duplicated(["kind", "event"]).any(), "Duplicate evaluation event IDs")
    counts = inventory.kind.value_counts().to_dict()
    require(counts == {"operational": 6, "manipulation": 180, "replay": 180},
            f"Unexpected evaluation inventory: {counts}")
    print("[PASS] Event inventory unchanged:", counts, flush=True)
    match = old.merge(scores, on=KEY, how="left", suffixes=("_old", "_new"),
                      validate="one_to_one", indicator=True)
    missing = match[match._merge.ne("both")]
    require(missing.empty, f"{len(missing)} old score windows missing. Examples: "
            + missing[KEY].head(5).to_string(index=False))
    for name in ["start_ns", "end_ns", "onset_ns"]:
        different = match[name + "_old"].ne(match[name + "_new"])
        require(not different.any(), f"{name}: {int(different.sum())} old timestamps changed")
    diagnostics = {}
    discrepant = np.zeros(len(match),dtype=bool)
    for name in ["DTAAD", "PatchAD"]:
        a = match[name + "_old"].to_numpy(dtype=float)
        b = match[name + "_new"].to_numpy(dtype=float)
        # Preserve the original 15B's asymmetric allclose argument order.
        equal = np.isclose(a, b, rtol=1e-4, atol=1e-6)
        diagnostic = dict(compared=len(a), mismatches=int((~equal).sum()),
                          max_absolute_difference=float(np.max(np.abs(a - b))))
        diagnostics[name] = diagnostic
        print(name, diagnostic, flush=True)
        discrepant |= ~equal
    mismatch=match.loc[discrepant,KEY+["DTAAD_old","DTAAD_new","PatchAD_old","PatchAD_new"]].copy()
    require(diagnostics["DTAAD"]["mismatches"]==90 and diagnostics["PatchAD"]["mismatches"]==0
            and mismatch.kind.eq("operational").all() and mismatch.event.eq("id_145").all()
            and mismatch.partition.eq("evaluation").all(),
            "Mismatch pattern differs from the observed 15B failure; stop for review.")
    mismatch.to_csv(OUT/"common_score_discrepancies.csv",index=False)
    print("[REVIEW] Exactly the previously reported 90 id_145 DTAAD score mismatches; GPU replay pending.",
          flush=True)
    new_only = scores.merge(old[KEY], on=KEY, how="left", indicator=True)
    new_only = new_only[new_only._merge.eq("left_only")]
    require(new_only.kind.eq("operational").all(),
            f"Unexpected new normal/attack windows: {int(new_only.kind.ne('operational').sum())}")
    print(f"[PASS] All {len(match):,} old windows retained; {len(new_only):,} new operational windows", flush=True)
    coverage = []
    for e in inventory[inventory.kind.eq("operational")].itertuples():
        a = old[(old.kind == "operational") & (old.event == e.event) &
                (old.partition == "evaluation") & (old.end_ns >= e.onset_ns)]
        b = scores[(scores.kind == "operational") & (scores.event == e.event) &
                   (scores.partition == "evaluation") & (scores.end_ns >= e.onset_ns)]
        coverage.append(dict(event=e.event, old_post_windows=len(a), corrected_post_windows=len(b)))
    cov = pd.DataFrame(coverage)
    require(cov.corrected_post_windows.ge(cov.old_post_windows).all(), "Operational coverage decreased")
    recovered = cov[cov.event.eq("id_146")]
    require(len(recovered) == 1 and int(recovered.iloc[0].old_post_windows) == 0
            and int(recovered.iloc[0].corrected_post_windows) == 621,
            "id_146 coverage does not reproduce the Phase 15A selected-channel diagnosis: "
            + recovered.to_string(index=False))
    print("[PASS] Coverage correction:", flush=True)
    print(cov.to_string(index=False), flush=True)
    cal = scores[(scores.partition == "calibration") & (scores.kind == "normal")]
    val = scores[scores.partition == "evaluation"]
    require(len(cal) > 100 and len(val) > 0 and cal.end_ns.max() < val.start_ns.min(),
            "Calibration temporal separation failed")
    print("[PASS] Chronological calibration separation", flush=True)
    substitute = scores.merge(old[KEY+["DTAAD","PatchAD"]],on=KEY,how="left",
                              suffixes=("","_archived"),validate="one_to_one",indicator=True)
    common=substitute._merge.eq("both")
    require(int(common.sum())==len(old), "Incorrect common-window substitution coverage")
    for model in ["DTAAD","PatchAD"]:
        substitute.loc[common,model]=substitute.loc[common,model+"_archived"]
    substitute=substitute[META+SCORE_COLS].copy()
    require(len(substitute)==len(scores) and np.array_equal(substitute[KEY].to_numpy(),scores[KEY].to_numpy()),
            "Substitution reordered windows")
    return scores, substitute, inventory, cov, {
        "old_common_windows": len(match),
        "added_operational_windows": len(new_only),
        "operational_events": len(cov),
        "operational_covered": int(cov.corrected_post_windows.gt(0).sum()),
        "calibration_normal_windows": len(cal),
        "evaluation_normal_windows": int(val.kind.eq("normal").sum()),
        "score_reproduction": diagnostics,
        "input_sha256": fingerprints,
    }


def evaluate(scores,inventory,output):
    output.mkdir(parents=True,exist_ok=False)
    cal=scores[(scores.partition=="calibration")&(scores.kind=="normal")].copy()
    val=scores[scores.partition=="evaluation"].copy()
    require(len(cal)>100 and cal.end_ns.max()<val.start_ns.min(),"Calibration temporal separation failed")
    refs={}
    for model in ["DTAAD","PatchAD"]:
        # Equal-weight percentile fusion against the same chronological normal calibration.
        # Separate pure detector and statistical extensions.
        for stat in ["stat_shift","stat_level"]:
            name=model+"_hybrid_"+stat.removeprefix("stat_")
            cref=(empirical_rank(cal[model],cal[model])+empirical_rank(cal[stat],cal[stat]))/2
            vref=(empirical_rank(cal[model],val[model])+empirical_rank(cal[stat],val[stat]))/2
            refs[name]=(cref,vref)
    for name in SCORE_COLS:
        refs[name]=(cal[name].to_numpy(),val[name].to_numpy())
    rows=[]; event_rows=[]
    normal=val.kind.eq("normal").to_numpy()
    for name,(ref,v) in refs.items():
        family="DTAAD" if name.startswith("DTAAD") else "PatchAD" if name.startswith("PatchAD") else "Statistical"
        for target in TARGETS:
            theta=float(np.quantile(ref,1-target,method="higher"))
            pred=val.assign(alert=v>theta)
            row=dict(family=family,score=name,target_fpr=target,threshold=theta,
                     normal_fpr=float(pred.loc[normal,"alert"].mean()),normal_windows=int(normal.sum()),
                     normal_fp=int(pred.loc[normal,"alert"].sum()))
            for kind in ["operational","manipulation","replay"]:
                inv=inventory[inventory.kind==kind]
                g=pred[pred.kind==kind]
                post=g[g.end_ns>=g.onset_ns]
                first=post[post.alert].groupby("event").end_ns.min().to_dict()
                covered=set(post.event); pre=set(g.loc[(g.end_ns<g.onset_ns)&g.alert,"event"])
                delays=[]
                for e in inv.itertuples():
                    delay=(int(first[e.event])-int(e.onset_ns))/1e9 if e.event in first else np.nan
                    if np.isfinite(delay):delays.append(delay)
                    event_rows.append(dict(score=name,target_fpr=target,kind=kind,event=e.event,
                        covered=e.event in covered,pre_alert=e.event in pre,delay_seconds=delay))
                n=len(inv)
                row.update({kind+"_events":n,kind+"_covered":len(covered),kind+"_detected":len(delays),
                    kind+"_recall":len(delays)/n,kind+"_median_delay_seconds":float(np.median(delays)) if delays else np.nan,
                    kind+"_pre_alert_events":len(pre)})
            rows.append(row)
    res=pd.DataFrame(rows)
    res.to_csv(output/"score_policy_comparison.csv",index=False)
    pd.DataFrame(event_rows).to_csv(output/"score_event_details.csv",index=False)
    # A diagnostic shortlist, never a final independent-test selection.
    eligible=res[(res.normal_fpr<=.05)&(res.manipulation_recall>=.95)].copy()
    eligible=eligible.sort_values(["operational_detected","replay_recall","normal_fpr","operational_median_delay_seconds"],
                                   ascending=[False,False,True,True])
    eligible.to_csv(output/"exploratory_shortlist.csv",index=False)
    cols=["family","score","target_fpr","normal_fpr","operational_detected","operational_events",
         "operational_median_delay_seconds","manipulation_recall","replay_recall","replay_pre_alert_events"]
    print("\n",output.name,"| score candidates:",len(res),"| exploratory eligible:",len(eligible),flush=True)
    print(eligible[cols].groupby("family",sort=False).head(5).to_string(index=False),flush=True)


    return res

def compare_policies(corrected, substituted):
    # Only base scores and rank-fusions that depend on them are meaningfully
    # checked by baseline substitution. Other features were not rescored.
    relevant=["DTAAD","PatchAD","DTAAD_hybrid_shift","DTAAD_hybrid_level",
              "PatchAD_hybrid_shift","PatchAD_hybrid_level"]
    a=corrected[corrected.score.isin(relevant)].copy()
    b=substituted[substituted.score.isin(relevant)].copy()
    merged=a.merge(b,on=["family","score","target_fpr"],suffixes=("_corrected","_substituted"),
                   validate="one_to_one")
    require(len(merged)==36,"Unexpected sensitivity configuration count")
    cols=["normal_fp","operational_detected","operational_pre_alert_events",
          "manipulation_detected","manipulation_pre_alert_events","replay_detected",
          "replay_pre_alert_events","operational_median_delay_seconds",
          "manipulation_median_delay_seconds","replay_median_delay_seconds"]
    different=np.zeros(len(merged),dtype=bool)
    for col in cols:
        x=merged[col+"_corrected"].to_numpy(dtype=float)
        y=merged[col+"_substituted"].to_numpy(dtype=float)
        same=np.isclose(x,y,rtol=0,atol=1e-9,equal_nan=True)
        merged[col+"_changed"]=~same
        different|=~same
    merged["summary_metric_changed"]=different
    # Compare per-event coverage, pre-onset alerts and first detection delay,
    # since identical aggregate medians may conceal individual changes.
    da=pd.read_csv(OUT/"corrected_cached"/"score_event_details.csv",dtype={"event":"string"})
    db=pd.read_csv(OUT/"archived_base_substitution"/"score_event_details.csv",dtype={"event":"string"})
    da=da[da.score.isin(relevant)]
    db=db[db.score.isin(relevant)]
    dm=da.merge(db,on=["score","target_fpr","kind","event"],suffixes=("_corrected","_substituted"),
                validate="one_to_one")
    require(len(dm)==36*366,"Unexpected sensitivity event detail count")
    delay_changed=~np.isclose(dm.delay_seconds_corrected.to_numpy(dtype=float),
                              dm.delay_seconds_substituted.to_numpy(dtype=float),
                              rtol=0,atol=1e-9,equal_nan=True)
    event_changed=(delay_changed|dm.covered_corrected.ne(dm.covered_substituted).to_numpy()|
                   dm.pre_alert_corrected.ne(dm.pre_alert_substituted).to_numpy())
    dm.loc[event_changed].to_csv(OUT/"changed_event_outcomes.csv",index=False)
    merged.to_csv(OUT/"baseline_substitution_sensitivity.csv",index=False)
    summary=dict(configurations_compared=len(merged),configs_with_summary_metric_changes=int(different.sum()),
                 event_outcomes_compared=len(dm),event_outcomes_changed=int(event_changed.sum()))
    print("\nBASE-SCORE SUBSTITUTION SENSITIVITY:",summary,flush=True)
    if different.any():
        print(merged.loc[different,["score","target_fpr","normal_fp_corrected","normal_fp_substituted",
                 "operational_detected_corrected","operational_detected_substituted",
                 "operational_median_delay_seconds_corrected","operational_median_delay_seconds_substituted"]
                 ].to_string(index=False),flush=True)
    return summary


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?",default="results/phase15b/20261210_131911_732214")
    args=parser.parse_args()
    cache=(ROOT/args.cache).resolve()
    require(cache.parent==(R/"phase15b").resolve(),"Expected a Phase 15B run directory")
    OUT=R/"phase15b_provisional"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter()
    print("PHASE 15B PROVISIONAL CACHE ANALYSIS | CPU/CSV only | validation only",flush=True)
    print("GPU REPLAY PENDING: Windows Smart App Control blocked unsigned torch_cuda.dll.",flush=True)
    print("Source:",cache,flush=True)
    try:
        scores,substitute,inventory,cov,summary=verify_cache(cache)
        cov.to_csv(OUT/"coverage_comparison.csv",index=False)
        a=evaluate(scores,inventory,OUT/"corrected_cached")
        b=evaluate(substitute,inventory,OUT/"archived_base_substitution")
        require(len(a)==84 and len(b)==84,"Policy counts incomplete")
        for name in ["corrected_cached","archived_base_substitution"]:
            require(len(pd.read_csv(OUT/name/"score_event_details.csv"))==84*len(inventory),
                    f"{name}: incomplete event details")
        sensitivity=compare_policies(a,b)
        summary.update(status="PROVISIONAL_ANALYSIS_COMPLETED_GPU_REPLAY_PENDING",gpu_replay_verified=False,
                       source_cache=str(cache.relative_to(ROOT)),score_configurations=len(a),
                       sensitivity=sensitivity,runtime_seconds=time.perf_counter()-begin,
                       limitations=[
                           "No production or independent-test claim. No final policy selected.",
                           "90 DTAAD base-score discrepancies remain unresolved under the original tolerance.",
                           "Coverage and common metadata audited against archived validation cache, not independently rescored.",
                           "Common baseline substitution is an empirical sensitivity check only; "
                           "added operational windows and other feature scores remain as cached.",
                           "Rank fusion recalibrated using substituted normal base scores; "
                           "feature-only variants are unchanged by design.",
                           "Targeted GPU replay still required before verification is complete.",
                           "Separate curated traces rather than a continuous mixed live stream."
                       ])
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("\nPROVISIONAL ANALYSIS COMPLETED - GPU VERIFICATION PENDING",flush=True)
        print("Results:",OUT,flush=True)
    except Exception as exc:
        print("\n[FAIL]",str(exc),flush=True)
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("Diagnostic:",OUT/"audit_failure.txt",flush=True)
        raise SystemExit(1) from exc


if __name__=="__main__":
    main()
