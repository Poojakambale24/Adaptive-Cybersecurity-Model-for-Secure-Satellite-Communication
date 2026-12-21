"""Phase 16D: read-only diagnosis of the completed independent test.

No inference, training, optimization, threshold changes, or new policy selection.
Test labels are used solely for descriptive error analysis. Investigate whether
score/telemetry distributions shift and whether false alarms cluster in time.
Do not use the test results to pick thresholds or claim a new independent result.
"""
from pathlib import Path
from datetime import datetime
from collections import deque
import ast
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
CACHE=R/"phase15b"/"20261210_131911_732214"
IFRUN=R/"phase16a"/"20261215_063559_970976"
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
SCORES=["DTAAD","PatchAD","stat_shift","stat_level","IsolationForest"]
PRIMARY={"IF_primary_budget_reference":"Isolation Forest",
         "DTAAD_adaptive_primary":"DTAAD",
         "PatchAD_fixed_primary":"PatchAD hybrid",
         "Statistical_fixed_reference":"Statistical shift"}
COLORS=["#4477AA","#CC6677","#228833","#AA3377"]
STEP=90_000_000_000
KINDS=("operational","manipulation","replay")
OUT=None

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(p): return json.loads(p.read_text(encoding="utf-8"))

def read_frame(p):
    return pd.read_csv(p,dtype={"kind":"string","event":"string","partition":"string"})

def latest_test():
    for p in sorted((R/"phase16b").glob("*/summary.json"),reverse=True):
        s=read_json(p)
        if s.get("status")=="PHASE16B_INDEPENDENT_TEST_COMPLETED": return p.parent,s
    raise ValueError("No completed Phase 16B run found")

def archived_policy_functions():
    # Execute only pure, reviewed functions from the existing Phase 16B script,
    # not its main program or PyTorch imports.
    source=ROOT/"16B_independent_test_evaluation.py"
    wanted={"require","empirical_rank","trace_alerts","score_ref","score_values","apply_policy","measure"}
    nodes=[n for n in ast.parse(source.read_text(encoding="utf-8-sig")).body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    require({n.name for n in nodes}==wanted and all(not n.decorator_list for n in nodes),"Cannot load archived policy functions")
    scope=dict(np=np,pd=pd,deque=deque,STEP=STEP,KINDS=KINDS)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),"exec"),scope)
    return scope

def qstats(x):
    a=np.asarray(x,dtype=float)
    require(len(a)>0 and np.isfinite(a).all(),"Missing or nonfinite distribution")
    q=np.quantile(a,[0,.01,.05,.25,.5,.75,.95,.99,1])
    return dict(n=len(a),min=float(q[0]),q01=float(q[1]),q05=float(q[2]),q25=float(q[3]),
                median=float(q[4]),q75=float(q[5]),q95=float(q[6]),q99=float(q[7]),max=float(q[8]))

def ks_distance(x,y):
    """Descriptive empirical CDF distance, not a significance test."""
    x=np.sort(np.asarray(x,dtype=float)); y=np.sort(np.asarray(y,dtype=float))
    z=np.sort(np.r_[x,y])
    return float(np.max(np.abs(np.searchsorted(x,z,side="right")/len(x)-np.searchsorted(y,z,side="right")/len(y))))

def distribution_rows(kind,name,ref,val,test):
    ref=np.asarray(ref,dtype=float)
    iq=float(np.quantile(ref,.75)-np.quantile(ref,.25))
    rmed=float(np.median(ref));q95=float(np.quantile(ref,.95))
    rows=[]
    for split,x in [("validation_calibration",ref),("validation_evaluation",val),("independent_test",test)]:
        qs=qstats(x)
        rows.append(dict(category=kind,variable=name,split=split,**qs,
             median_change_from_calibration=qs["median"]-rmed,calibration_iqr=iq,
             median_change_calibration_iqr=(qs["median"]-rmed)/iq if iq>1e-8 else np.nan,
             fraction_above_calibration_q95=float(np.mean(np.asarray(x)>q95)),
             ks_distance_to_calibration=ks_distance(ref,x)))
    return rows

def normal_features(x):
    require(x.ndim==3 and x.shape[1:]==(20,3) and np.isfinite(x).all(),"Invalid telemetry windows")
    x=x.astype(np.float64)
    d=np.diff(x,axis=1)
    groups={"mean":x.mean(axis=1),"std":x.std(axis=1),"abs_step_change":np.abs(d).mean(axis=1),
            "abs_recent_level_change":np.abs(x[:,-5:].mean(axis=1)-x[:,:15].mean(axis=1))}
    return {f"ch{c}_{name}":a[:,i] for name,a in groups.items() for i,c in enumerate([14,21,29])}

def block_metrics(frame,score,alerts,thresholds,split,model,nblocks=8):
    normal=np.flatnonzero(frame.kind.eq("normal").to_numpy())
    order=normal[np.argsort(frame.end_ns.to_numpy(dtype=np.int64)[normal],kind="stable")]
    out=[]
    for i,idx in enumerate(np.array_split(order,nblocks),1):
        if not len(idx): continue
        ends=frame.end_ns.to_numpy(dtype=np.int64)[idx]
        out.append(dict(model=model,split=split,block=i,start_utc=pd.to_datetime(int(ends.min()),unit="ns",utc=True).isoformat(),
                        end_utc=pd.to_datetime(int(ends.max()),unit="ns",utc=True).isoformat(),
                        windows=len(idx),false_alerts=int(alerts[idx].sum()),fpr=float(alerts[idx].mean()),
                        median_score=float(np.median(score[idx])),median_threshold=float(np.median(thresholds[idx])),
                        fraction_above_base=np.nan))
    return out

def compare_metric(actual,expected,config):
    keys=["normal_windows","normal_fp","normal_fpr"]+[k+"_"+field for k in KINDS for field in
          ("events","covered","detected","recall","median_delay_seconds","pre_alert_events")]
    for k in keys:
        v=expected[k]
        require(np.isclose(actual[k],np.nan if v is None else v,rtol=1e-10,atol=1e-12,equal_nan=True),
                f"{config}: {k} mismatch: {actual[k]} vs {v}")

def plots(normal_scores,blocktable):
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,(name,ref,val,test,theta) in zip(axes.flat,normal_scores):
        for x,label,color in [(ref,"Calibration","#888888"),(val,"Validation","#4477AA"),(test,"Held-out test","#CC6677")]:
            xx=np.sort(x);ax.plot(xx,np.arange(1,len(xx)+1)/len(xx),label=label,color=color,lw=1.5)
        ax.axvline(theta,color="#222222",ls="--",lw=1,label="Frozen initial threshold")
        ax.set_title(name);ax.set_xlabel("Anomaly score");ax.set_ylabel("Empirical CDF");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Normal-candidate score distributions (descriptive)")
    fig.savefig(OUT/"normal_score_shift.png",dpi=190);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for (name,c),color in zip(PRIMARY.items(),COLORS):
        t=blocktable[(blocktable.model==c)&(blocktable.split=="test")]
        ax.plot(t.block,100*t.fpr,marker="o",label=c,color=color,lw=1.8)
    ax.axhline(5,color="#888888",ls="--",lw=1,label="5% exploratory reference")
    ax.set(xlabel="Chronological block (equal normal-window counts)",ylabel="Normal-candidate FPR (%)",
           title="Held-out test false alarms across time");ax.set_xticks(range(1,9));ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/"test_fpr_by_period.png",dpi=190);plt.close(fig)

def main():
    global OUT
    OUT=R/"phase16d"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    print("PHASE 16D | descriptive test error diagnosis | no tuning, training or inference",flush=True)
    try:
        testdir,summary=latest_test()
        print("Test source:",testdir,flush=True)
        for f,k in [("test_rolling_inputs.npz","test_input_sha256"),("test_input_manifest.csv","test_manifest_sha256"),
                    ("test_policy_alerts.npz","test_alerts_sha256")]:
            require(sha(testdir/f)==summary[k],f"Phase 16B artifact changed: {f}")
        ifsum=read_json(IFRUN/"summary.json")
        require(ifsum["status"]=="PHASE16A_MATCHED_IF_VALIDATION_COMPLETED","Phase 16A incomplete")
        require(sha(IFRUN/"validation_rolling_inputs.npz")==ifsum["rolling_input_sha256"],"Validation inputs changed")
        require(sha(IFRUN/"rolling_input_manifest.csv")==ifsum["rolling_input_manifest_sha256"],"Validation manifest changed")
        recovery=read_json(R/"phase15b_recovery"/"20261215_062914_307429"/"summary.json")
        require(sha(CACHE/"rolling_score_bank.csv")==recovery["input_sha256"]["new_scores"],"Validation cache changed")
        require(sha(CACHE/"event_inventory.csv")==recovery["input_sha256"]["new_inventory"],"Validation event inventory changed")
        plan=read_json(testdir/"frozen_test_policy_config.json")
        require(plan["status"]=="FROZEN_BEFORE_TEST","Missing detector freeze")
        configs=plan["configs"];ids=[c["config_id"] for c in configs]
        require(len(ids)==14 and set(PRIMARY).issubset(ids),"Unexpected frozen configuration")
        val=read_frame(CACHE/"rolling_score_bank.csv")
        ifval=read_frame(IFRUN/"if_rolling_scores.csv")
        vm=read_frame(IFRUN/"rolling_input_manifest.csv")
        pd.testing.assert_frame_equal(val[META],ifval[META],check_dtype=False,check_exact=True)
        pd.testing.assert_frame_equal(val[META],vm[META],check_dtype=False,check_exact=True)
        val["IsolationForest"]=ifval["IsolationForest"].to_numpy()
        test=read_frame(testdir/"test_score_bank.csv")
        tm=read_frame(testdir/"test_input_manifest.csv")
        pd.testing.assert_frame_equal(test[META],tm[META],check_dtype=False,check_exact=True)
        require(len(test)==summary["input_windows"] and test.partition.eq("evaluation").all(),"Invalid test cache")
        require(np.isfinite(val[SCORES].to_numpy()).all() and np.isfinite(test[SCORES].to_numpy()).all(),"Nonfinite scores")
        cal_mask=(val.kind.eq("normal")&val.partition.eq("calibration")).to_numpy()
        eval_mask=(val.kind.eq("normal")&val.partition.eq("evaluation")).to_numpy()
        test_mask=test.kind.eq("normal").to_numpy()
        cal=val[cal_mask].copy()
        v=val[val.partition.eq("evaluation")].sort_values(["kind","event","end_ns"]).reset_index(drop=True)
        require(cal.end_ns.max()<v.start_ns.min() and v.end_ns.max()<test.start_ns.min(),"Temporal partition overlap")
        require(int(test_mask.sum())==summary["normal_candidate_windows"],"Normal test count mismatch")
        vi=read_frame(CACHE/"event_inventory.csv")
        vi=vi[vi.partition.eq("evaluation")]
        ti=read_frame(testdir/"test_event_inventory.csv")
        require(ti.kind.value_counts().to_dict()==summary["events"],"Test event inventory differs")
        with np.load(testdir/"test_policy_alerts.npz",allow_pickle=False) as z:
            stored_ids=z["config_ids"].tolist(); stored_alert=z["alerts"];stored_threshold=z["thresholds"]
        require(ids==stored_ids and stored_alert.shape==stored_threshold.shape==(14,len(test)),"Invalid frozen policy arrays")
        testmetrics=pd.read_csv(testdir/"test_policy_metrics.csv").set_index("config_id")
        fn=archived_policy_functions()
        print("[PASS] Verified test and validation artifacts, chronology, and frozen policy arrays",flush=True)
        drows=[];frows=[];blocks=[];event_rows=[];normal_scores=[]
        for name in SCORES:
            drows+=distribution_rows("raw_score",name,cal[name],val.loc[eval_mask,name],test.loc[test_mask,name])
        for cid,name in PRIMARY.items():
            c=next(c for c in configs if c["config_id"]==cid)
            j=ids.index(cid)
            base=float(c["initial_threshold"])
            ref=fn["score_ref"](cal,c["score_spec"])
            vs,va,vt,vu,vtr=fn["apply_policy"](v,cal,c)
            ts,ta,tt,tu,ttr=fn["apply_policy"](test,cal,c)
            require(np.array_equal(ta,stored_alert[j]),f"{cid}: stored alerts not reproduced")
            require(np.allclose(tt,stored_threshold[j],atol=1e-12,rtol=1e-10),f"{cid}: stored thresholds not reproduced")
            vr,_=fn["measure"](v,vi,va,c,vu,vtr)
            tr,ev=fn["measure"](test,ti,ta,c,tu,ttr)
            compare_metric(vr,c["validation_metrics"],cid);compare_metric(tr,testmetrics.loc[cid],cid)
            event_rows.extend(ev)
            vn=v.kind.eq("normal").to_numpy()
            drows+=distribution_rows("primary_policy_score",name,ref,vs[vn],ts[test_mask])
            normal_scores.append((name,ref,vs[vn],ts[test_mask],base))
            for split,s,a,t,fr,normal in [("validation",vs,va,vt,v,vn),("test",ts,ta,tt,test,test_mask)]:
                frows.append(dict(model=name,config_id=cid,split=split,normal_windows=int(normal.sum()),
                  false_alerts=int(a[normal].sum()),normal_fpr=float(a[normal].mean()),initial_threshold=base,
                  base_threshold_exceedance=float((s[normal]>base).mean()),
                  median_score=float(np.median(s[normal])),q95_score=float(np.quantile(s[normal],.95)),
                  median_effective_threshold=float(np.median(t[normal])),min_effective_threshold=float(t[normal].min()),
                  max_effective_threshold=float(t[normal].max()),
                  fraction_threshold_changed=float((~np.isclose(t[normal],base,atol=1e-12,rtol=1e-10)).mean()),
                  fraction_normal_alerts_within_base_alerts=float((a[normal]&(s[normal]>base)).sum()/max(1,int(a[normal].sum())))))
                rows=block_metrics(fr,s,a,t,split,name)
                normal_idx=np.flatnonzero(normal)
                order=normal_idx[np.argsort(fr.end_ns.to_numpy(dtype=np.int64)[normal_idx],kind="stable")]
                for row,ix in zip(rows,np.array_split(order,8)):
                    row["fraction_above_base"]=float((s[ix]>base).mean())
                blocks.extend(rows)
            print("[PASS]",name,"frozen validation/test outcomes reproduced",flush=True)
        # Analyze actual input shift on the already saved matched normal windows;
        # no model scoring and no reconstruction from raw telemetry.
        with np.load(IFRUN/"validation_rolling_inputs.npz",allow_pickle=False) as z: Xv=z["X"]
        with np.load(testdir/"test_rolling_inputs.npz",allow_pickle=False) as z: Xt=z["X"]
        require(Xv.shape==(len(val),20,3) and Xt.shape==(len(test),20,3),"Rolling input/manifest alignment failed")
        a=normal_features(Xv[cal_mask]);b=normal_features(Xv[eval_mask]);c=normal_features(Xt[test_mask]);del Xv,Xt
        for name in a: drows+=distribution_rows("telemetry_feature",name,a[name],b[name],c[name])
        distributions=pd.DataFrame(drows);ft=pd.DataFrame(frows);bt=pd.DataFrame(blocks);et=pd.DataFrame(event_rows)
        distributions.to_csv(OUT/"distribution_diagnostics.csv",index=False)
        ft.to_csv(OUT/"frozen_threshold_diagnostics.csv",index=False)
        bt.to_csv(OUT/"chronological_fpr_blocks.csv",index=False)
        et.to_csv(OUT/"primary_event_diagnostics.csv",index=False)
        print("\nFPR AND THRESHOLD DIAGNOSIS (fractions; no new policy evaluated)",flush=True)
        print(ft[["model","split","normal_fpr","base_threshold_exceedance","initial_threshold","median_score",
                  "median_effective_threshold","fraction_threshold_changed"]].to_string(index=False),flush=True)
        print("\nNORMAL SCORE SHIFT (DESCRIPTIVE)",flush=True)
        print(distributions[(distributions.category=="raw_score")&(distributions.split=="independent_test")][
          ["variable","median","median_change_calibration_iqr","fraction_above_calibration_q95","ks_distance_to_calibration"]].to_string(index=False),flush=True)
        print("\nNORMAL TELEMETRY SHIFT (largest empirical CDF distances first)",flush=True)
        print(distributions[(distributions.category=="telemetry_feature")&(distributions.split=="independent_test")].sort_values("ks_distance_to_calibration",ascending=False)[
          ["variable","median","median_change_from_calibration","median_change_calibration_iqr","ks_distance_to_calibration"]].to_string(index=False),flush=True)
        print("\nTEST FPR BY CHRONOLOGICAL NORMAL-WINDOW BLOCK (%; 8 equal-count blocks)",flush=True)
        print((100*bt[bt.split=="test"].pivot(index="block",columns="model",values="fpr")).round(2).to_string(),flush=True)
        print("\nOPERATIONAL EVENT COVERAGE AND FIRST ALERT DELAY (seconds; NaN = no detection)",flush=True)
        op=et[et.kind=="operational"].copy();op["model"]=op.config_id.map(PRIMARY)
        print(op.pivot(index="event",columns="model",values="delay_seconds").to_string(),flush=True)
        print("Events without any eligible rolling window:",sorted(op.loc[~op.covered,"event"].unique().tolist()),flush=True)
        plots(normal_scores,bt)
        out=dict(status="PHASE16D_DESCRIPTIVE_DIAGNOSIS_COMPLETED",source=str(testdir.relative_to(ROOT)),
                 runtime_seconds=time.perf_counter()-start,files=["distribution_diagnostics.csv","frozen_threshold_diagnostics.csv",
                     "chronological_fpr_blocks.csv","primary_event_diagnostics.csv","normal_score_shift.png","test_fpr_by_period.png"],
                 limitations=["Test error analysis only; no alternative thresholds or new detector policies tested.",
                    "CDF distances and quantile differences are descriptive; correlated telemetry windows invalidate naive independent-sample significance tests.",
                    "Normal candidates are not independently certified clean; differences are compatible with distribution shift but not definitive proof of the cause.",
                    "Chronological blocks use equal counts of normal-candidate windows, not equal wall-clock durations.",
                    "No new independent performance claim from any future post-test changes without fresh unseen test data."])
        (OUT/"summary.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
        print("\nPHASE 16D DIAGNOSIS COMPLETED",flush=True);print("Results:",OUT,flush=True)
    except Exception as exc:
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",exc,flush=True);print("Diagnostic:",OUT/"audit_failure.txt",flush=True)
        raise SystemExit(1) from exc

if __name__=="__main__":main()
