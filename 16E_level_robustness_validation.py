"""One targeted follow-up to Phase 16D: additive level robustness.

TRAIN + VALIDATION ONLY. Never reads any independent test artifact or split.
Weights and original results are unchanged. The follow-up was motivated by
already observed earlier test errors; this is exploratory validation evidence,
NOT a new independent test. Simulated constant measurement offsets are stress
scenarios, not claims about actual causes of the held-out errors.
"""
from pathlib import Path
from datetime import datetime
import importlib.util
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
CACHE=R/"phase15b"/"20261210_131911_732214"
IFRUN=R/"phase16a"/"20261215_063559_970976"
REPLAY=R/"phase15b_recovery"/"20261215_062914_307429"
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
KINDS=("operational","manipulation","replay")
TARGETS=(.01,.05,.10,.20)
SCENARIOS=("clean","positive_level_offset","negative_level_offset")
# Fixed beforehand for this validation experiment, not estimated from test data.
STRESS_MULTIPLIER=.5
PREFIX=10
FPR_BUDGET=.05
MANIP_MIN=.95
REPLAY_MIN=.90
SCORE_KEYS=["DTAAD","PatchAD","stat_shift","stat_level","IsolationForest"]
SPECS={
    "IF_raw":("IsolationForest",None,"Isolation Forest","raw"),
    "IF_centered":("IsolationForest",None,"Isolation Forest","centered"),
    "DTAAD_raw":("DTAAD",None,"DTAAD","raw"),
    "DTAAD_raw_shift_hybrid":("DTAAD","stat_shift","DTAAD","raw_hybrid"),
    "DTAAD_centered":("DTAAD",None,"DTAAD","centered"),
    "DTAAD_centered_shift_hybrid":("DTAAD","stat_shift","DTAAD","centered_hybrid"),
    "PatchAD_raw":("PatchAD",None,"PatchAD","raw"),
    "PatchAD_raw_shift_hybrid":("PatchAD","stat_shift","PatchAD","raw_hybrid"),
    "PatchAD_centered":("PatchAD",None,"PatchAD","centered"),
    "PatchAD_centered_shift_hybrid":("PatchAD","stat_shift","PatchAD","centered_hybrid"),
    "Statistical_shift":("stat_shift",None,"Statistical","raw"),
}
OUT=None

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(p): return json.loads(p.read_text(encoding="utf-8"))

def read_frame(p):
    return pd.read_csv(p,dtype={"kind":"string","event":"string","partition":"string"})

def load_module():
    # Module main is guarded; loading its scoring/model definitions does not
    # execute the held-out evaluation or read test files.
    path=ROOT/"16B_independent_test_evaluation.py"
    spec=importlib.util.spec_from_file_location("frozen_model_helpers",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def center(x,anchor):
    """Translate the whole window, preserving within-window temporal differences."""
    x=np.asarray(x,dtype=np.float64)
    return np.ascontiguousarray(x-x[:,:PREFIX,:].mean(axis=1,keepdims=True)+anchor.reshape(1,1,3),dtype=np.float32)

def add_offset(x,offset):
    return np.ascontiguousarray(x.astype(np.float64)+offset.reshape(1,1,3),dtype=np.float32)

def rank(reference,values):
    r=np.sort(np.asarray(reference,dtype=float))
    return (np.searchsorted(r,values,side="right")+.5)/(len(r)+1)

def fusion(cal,part,a,b):
    if b is None: return part[a].to_numpy(dtype=float)
    return (rank(cal[a],part[a])+rank(cal[b],part[b]))/2

def score_bank(x,dl,helper,if_model,extract,tag):
    started=time.perf_counter()
    chunks=[];n=len(x)
    for start in range(0,n,4096):
        xx=x[start:start+4096]
        a=dl(xx)
        h=helper.if_scores(if_model,extract,xx,batch=8192,progress=False)
        chunks.append(np.column_stack([a,h]))
        if start==0 or (start//4096+1)%4==0 or start+4096>=n:
            torch.cuda.synchronize()
            print(f"  {tag}: {min(start+4096,n):,}/{n:,} | {time.perf_counter()-started:.1f}s",flush=True)
    z=np.concatenate(chunks,axis=0)
    require(z.shape==(n,len(SCORE_KEYS)) and np.isfinite(z).all(),"Invalid model scores")
    return pd.DataFrame(z,columns=SCORE_KEYS)

def compare_clean(clean,archive,indices):
    rows=[]
    for key in SCORE_KEYS:
        a=clean[key].to_numpy();b=archive.iloc[indices][key].to_numpy()
        diff=np.abs(a-b)
        rows.append(dict(score=key,rows=len(a),max_abs_difference=float(diff.max()),
                         median_abs_difference=float(np.median(diff)),
                         fraction_outside_diagnostic_tolerance=float((~np.isclose(a,b,rtol=1e-3,atol=1e-5)).mean())))
        # IF and statistical calculations should reproduce closely. DL batching
        # can differ slightly from original small trace-based batches; require
        # that the large majority of scores reproduce within diagnostic tolerance.
        if key in ("IsolationForest","stat_shift","stat_level"):
            require(np.allclose(a,b,rtol=1e-7,atol=1e-8),f"{key}: raw score replay differs")
        else:
            require(rows[-1]["fraction_outside_diagnostic_tolerance"]<=.01,
                    f"{key}: too many raw-score differences; review batching")
    return rows

def policy_metrics(measure,meta,inventory,alerts,name,target):
    cfg=dict(config_id=name,score=name,policy="fixed",role="validation-level robustness experiment",
             nominal_calibration_target=target)
    return measure(meta,inventory,alerts,cfg)

def summarize(rows):
    out=[]
    for (name,target),g in rows.groupby(["candidate","target_fpr"],sort=False):
        require(set(g.scenario)==set(SCENARIOS),"Incomplete stress scenario grid")
        c=g[g.scenario.eq("clean")].iloc[0]
        out.append(dict(candidate=name,family=c.family,representation=c.representation,target_fpr=target,
             clean_fpr=c.normal_fpr,worst_case_fpr=g.normal_fpr.max(),
             clean_operational_detected=c.operational_detected,min_operational_detected=g.operational_detected.min(),
             clean_operational_median_delay_seconds=c.operational_median_delay_seconds,
             min_manipulation_recall=g.manipulation_recall.min(),min_replay_recall=g.replay_recall.min(),
             clean_manipulation_recall=c.manipulation_recall,clean_replay_recall=c.replay_recall,
             worst_replay_pre_alert_events=g.replay_pre_alert_events.max(),
             all_scenarios_budget_met=bool((g.normal_fpr<=FPR_BUDGET).all() and
                                           (g.manipulation_recall>=MANIP_MIN).all() and (g.replay_recall>=REPLAY_MIN).all())))
    return pd.DataFrame(out)

def paired_comparisons(rows):
    pairs=[("IF_raw","IF_centered"),("DTAAD_raw","DTAAD_centered"),
           ("DTAAD_raw_shift_hybrid","DTAAD_centered_shift_hybrid"),
           ("PatchAD_raw","PatchAD_centered"),
           ("PatchAD_raw_shift_hybrid","PatchAD_centered_shift_hybrid")]
    out=[]
    for raw,centered in pairs:
        a=rows[rows.candidate.eq(raw)];b=rows[rows.candidate.eq(centered)]
        for target in TARGETS:
            for scenario in SCENARIOS:
                x=a[(a.target_fpr==target)&(a.scenario==scenario)].iloc[0]
                y=b[(b.target_fpr==target)&(b.scenario==scenario)].iloc[0]
                out.append(dict(raw=raw,centered=centered,target_fpr=target,scenario=scenario,
                    raw_fpr=x.normal_fpr,centered_fpr=y.normal_fpr,fpr_reduction_pp=100*(x.normal_fpr-y.normal_fpr),
                    operational_detected_change=int(y.operational_detected-x.operational_detected),
                    manipulation_recall_change_pp=100*(y.manipulation_recall-x.manipulation_recall),
                    replay_recall_change_pp=100*(y.replay_recall-x.replay_recall),
                    raw_operational_delay=x.operational_median_delay_seconds,centered_operational_delay=y.operational_median_delay_seconds))
    return pd.DataFrame(out)

def main():
    global OUT
    OUT=R/"phase16e"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    print("PHASE 16E | level-centering robustness experiment | TRAIN + VALIDATION ONLY | frozen weights",flush=True)
    try:
        require(torch.cuda.is_available(),"CUDA unavailable; use verified WSL environment")
        rec=read_json(REPLAY/"summary.json");ift=read_json(IFRUN/"summary.json")
        require(rec["status"]=="PHASE15B_TARGETED_RECOVERY_COMPLETED" and ift["status"]=="PHASE16A_MATCHED_IF_VALIDATION_COMPLETED","Required validation audit incomplete")
        require(sha(CACHE/"rolling_score_bank.csv")==rec["input_sha256"]["new_scores"],"Validation score cache changed")
        require(sha(CACHE/"event_inventory.csv")==rec["input_sha256"]["new_inventory"],"Validation inventory changed")
        require(sha(CACHE/"statistical_reference.npz")==rec["input_sha256"]["statistical_reference"],"Statistical reference changed")
        for path,h in rec["targeted_replay"]["current_checkpoint_sha256"].items():
            require(sha(ROOT/path)==h,f"DL checkpoint changed: {path}")
        for f,k in [("validation_rolling_inputs.npz","rolling_input_sha256"),("rolling_input_manifest.csv","rolling_input_manifest_sha256")]:
            require(sha(IFRUN/f)==ift[k],f"Matched validation {f} changed")
        frame=read_frame(IFRUN/"rolling_input_manifest.csv")
        archived=read_frame(CACHE/"rolling_score_bank.csv");ifa=read_frame(IFRUN/"if_rolling_scores.csv")
        pd.testing.assert_frame_equal(frame[META],archived[META],check_dtype=False,check_exact=True)
        pd.testing.assert_frame_equal(frame[META],ifa[META],check_dtype=False,check_exact=True)
        archived["IsolationForest"]=ifa["IsolationForest"].to_numpy()
        with np.load(IFRUN/"validation_rolling_inputs.npz",allow_pickle=False) as z:X=z["X"]
        require(X.shape==(66280,20,3) and len(frame)==len(X) and np.isfinite(X).all(),"Invalid validation inputs")
        cal_ix=np.flatnonzero((frame.kind.eq("normal")&frame.partition.eq("calibration")).to_numpy())
        eval_ix=np.flatnonzero(frame.partition.eq("evaluation").to_numpy())
        require(len(cal_ix)>100 and frame.iloc[cal_ix].end_ns.max()<frame.iloc[eval_ix].start_ns.min(),"Validation calibration separation failed")
        evaluation=frame.iloc[eval_ix].reset_index(drop=True)
        inventory=read_frame(CACHE/"event_inventory.csv")
        inventory=inventory[inventory.partition.eq("evaluation")]
        require(inventory.kind.value_counts().to_dict()=={"operational":6,"manipulation":180,"replay":180},"Unexpected validation evaluation inventory")
        with np.load(R/"phase9a1/train_normal.npz",allow_pickle=False) as z:train=z["X"]
        require(train.shape==(18947,20,3) and np.isfinite(train).all(),"Invalid training-only reference")
        level=train.astype(np.float64)[:,:PREFIX].mean(axis=1)
        anchor=np.median(level,axis=0);iqr=np.quantile(level,.75,axis=0)-np.quantile(level,.25,axis=0)
        del train,level
        require((iqr>1e-8).all(),"Degenerate training level reference")
        offset=STRESS_MULTIPLIER*iqr
        # Mathematical and numerical centering checks before model scoring.
        example=X[eval_ix[:512]]
        h=center(example,anchor);hp=center(add_offset(example,offset),anchor);hm=center(add_offset(example,-offset),anchor)
        require(np.allclose(h,hp,atol=2e-6,rtol=1e-6) and np.allclose(h,hm,atol=2e-6,rtol=1e-6),"Centering invariance failed")
        require(np.allclose(np.diff(h,axis=1),np.diff(example,axis=1),atol=2e-6,rtol=1e-6),"Within-window changes were not preserved")
        module=load_module();helper=module.load_helper()
        ifmodel,extract,_,ifpath=helper.load_if()
        require(sha(ifpath)==ift["if_checkpoint_sha256"],"Isolation Forest checkpoint changed")
        dl=module.load_scoring_models()
        # Freeze the experiment before any new validation scores are examined.
        protocol=dict(status="EXPLORATORY_VALIDATION_PROTOCOL",train_reference="phase9a1/train_normal.npz",
                      anchor=anchor.tolist(),training_level_iqr=iqr.tolist(),stress_offset=offset.tolist(),
                      first_half_samples=PREFIX,stress_multiplier=STRESS_MULTIPLIER,scenarios=list(SCENARIOS),
                      targets=list(TARGETS),specs=SPECS,budgets=dict(normal_fpr=FPR_BUDGET,manipulation_recall=MANIP_MIN,replay_recall=REPLAY_MIN),
                      calibration_windows=len(cal_ix),evaluation_windows=len(eval_ix),
                      notes=["All thresholds estimated on unperturbed chronological validation calibration normal candidates only.",
                             "No threshold retuning on shifted scenarios; no independent test files accessed.",
                             "Shift magnitude derived from training-only IQR, not chosen by testing actual held-out errors.",
                             "Uniform additive offsets across every sample and channel for complete traces; stress model, not actual measured drift.",
                             "Centered inference may hide sustained anomaly level changes. Fixed policies isolate effect of input transformation.",
                             "Existing Phase 16B results remain unchanged. Fresh unseen data required for any independent follow-up."])
        (OUT/"experiment_config.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
        print("[PASS] Verified validation artifacts, frozen weights and additive-shift invariance",flush=True)
        print("Training anchors:",anchor,"| stress offsets +/-:",offset,flush=True)
        # Recompute raw/centered scores in the SAME bulk batching layout for both
        # arms within each subset. No new training or raw telemetry reads.
        ci=X[cal_ix];ei=X[eval_ix];del X
        print("Scoring clean calibration references",flush=True)
        cal_raw=score_bank(ci,dl,helper,ifmodel,extract,"calibration raw")
        cal_center=score_bank(center(ci,anchor),dl,helper,ifmodel,extract,"calibration centered")
        del ci
        refs={}
        for name,(a,b,family,representation) in SPECS.items():
            bank=cal_center if representation.startswith("centered") else cal_raw
            # The short-term statistical shift score is computed from raw data
            # for all hybrids; centering adds no new information to this feature.
            bank=bank.copy();bank["stat_shift"]=cal_raw["stat_shift"]
            ref=fusion(bank,bank,a,b)
            refs[name]=(bank,ref)
        cal_raw.to_csv(OUT/"calibration_raw_scores.csv",index=False)
        cal_center.to_csv(OUT/"calibration_centered_scores.csv",index=False)
        audit=compare_clean(cal_raw,archived,cal_ix)
        rows=[];events=[]
        for scenario,delta in zip(SCENARIOS,[np.zeros(3),offset,-offset]):
            print("\nScenario:",scenario,flush=True)
            xx=ei if scenario=="clean" else add_offset(ei,delta)
            raw=score_bank(xx,dl,helper,ifmodel,extract,scenario+" raw")
            centered=score_bank(center(xx,anchor),dl,helper,ifmodel,extract,scenario+" centered")
            if scenario=="clean":audit+=compare_clean(raw,archived,eval_ix)
            raw.to_csv(OUT/(scenario+"_raw_scores.csv"),index=False)
            centered.to_csv(OUT/(scenario+"_centered_scores.csv"),index=False)
            for name,(a,b,family,representation) in SPECS.items():
                bank,ref=refs[name]
                part=centered.copy() if representation.startswith("centered") else raw.copy()
                part["stat_shift"]=raw["stat_shift"]
                values=fusion(bank,part,a,b)
                for target in TARGETS:
                    theta=float(np.quantile(ref,1-target,method="higher"))
                    alert=values>theta
                    row,detail=policy_metrics(module.measure,evaluation,inventory,alert,name,target)
                    row.update(candidate=name,family=family,representation=representation,scenario=scenario,initial_threshold=theta)
                    rows.append(row)
                    for d in detail:d.update(candidate=name,scenario=scenario,target_fpr=target)
                    events.extend(detail)
            del raw,centered,xx
        pd.DataFrame(audit).to_csv(OUT/"raw_score_reproduction.csv",index=False)
        table=pd.DataFrame(rows)
        require(len(table)==len(SPECS)*len(TARGETS)*len(SCENARIOS),"Incomplete planned grid")
        table.to_csv(OUT/"validation_scenario_metrics.csv",index=False)
        pd.DataFrame(events).to_csv(OUT/"validation_scenario_events.csv",index=False)
        robust=summarize(table)
        robust.to_csv(OUT/"robustness_summary.csv",index=False)
        paired_comparisons(table).to_csv(OUT/"raw_vs_centered_same_target.csv",index=False)
        # Report all candidates that meet the predeclared budgets in all 3
        # scenarios; no selection using held-out outcomes.
        eligible=robust[robust.all_scenarios_budget_met].sort_values(
            ["min_operational_detected","min_replay_recall","worst_case_fpr","clean_operational_median_delay_seconds"],
            ascending=[False,False,True,True])
        eligible.to_csv(OUT/"robust_budget_eligible.csv",index=False)
        columns=["candidate","target_fpr","clean_fpr","worst_case_fpr","clean_operational_detected",
                 "min_operational_detected","min_manipulation_recall","min_replay_recall","all_scenarios_budget_met"]
        print("\nALL VALIDATION ROBUSTNESS RESULTS (3 scenarios per candidate)",flush=True)
        print(robust[columns].to_string(index=False),flush=True)
        print("\nBUDGET-ELIGIBLE VALIDATION CANDIDATES:",len(eligible),flush=True)
        print(eligible[columns].to_string(index=False) if len(eligible) else "None. No robustness claim.",flush=True)
        print("\nValidation-only; no independent test claims from this follow-up.",flush=True)
        (OUT/"summary.json").write_text(json.dumps(dict(status="PHASE16E_VALIDATION_COMPLETED",
          validation_only=True,training_performed=False,independent_test_accessed=False,
          total_configs=len(robust),scenario_evaluations=len(table),eligible_configs=len(eligible),
          runtime_seconds=time.perf_counter()-begin,
          limitations=["Exploratory follow-up informed by earlier test error diagnosis.",
              "Synthetic constant offsets cannot establish robustness to arbitrary drift or real attacks.",
              "No changes to original Phase 16B models, thresholds or results; fresh unseen data needed for confirmation.",
              "Fixed-threshold comparison isolates centering; not evidence of adaptive threshold improvement.",
              "Original and centered configurations use same new bulk inference layout, which may produce small numerical differences from earlier trace batches.",
              "Centering can mask persistent level anomalies; event recall/delay must be evaluated separately."]),indent=2),encoding="utf-8")
        print("\nPHASE 16E COMPLETED",flush=True);print("Results:",OUT,flush=True)
    except Exception as exc:
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",exc,flush=True);print("Diagnostic:",OUT/"audit_failure.txt",flush=True)
        raise SystemExit(1) from exc

if __name__=="__main__":main()
