"""Phase 15C: focused causal threshold comparison on the Phase 15B validation cache.

No model training, PyTorch, GPU, test access, or modifications to old results.
The 15B targeted GPU replay is still pending. All metrics are exploratory.
Label information is used only for offline data selection, calibration and
evaluation. The threshold function sees only scores and endpoint times.
"""
from pathlib import Path
from datetime import datetime
from collections import deque
import hashlib
import json
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
CACHE = R / "phase15b" / "20261210_131911_732214"
ANALYSIS = R / "phase15b_provisional" / "20261215_111156_020174"
OLD = R / "phase13c"
STEP = 90_000_000_000
KEY = ["kind", "event", "partition", "offset"]
KINDS = ("operational", "manipulation", "replay")
TARGETS = (.01,.03,.05,.10,.15,.20)
# Focused shortlist selected from 15B: pure models, promising hybrids, statistical control.
SPECS = {
    "DTAAD": ("DTAAD", None),
    "DTAAD_hybrid_level": ("DTAAD", "stat_level"),
    "DTAAD_hybrid_shift": ("DTAAD", "stat_shift"),
    "PatchAD": ("PatchAD", None),
    "PatchAD_hybrid_shift": ("PatchAD", "stat_shift"),
    "stat_shift": ("stat_shift", None),
}
# Predeclared causal rules; no use of event identity, label, onset or future score.
POLICIES = {
    "fixed": None,
    "causal_long": dict(history=128, warmup=32, update_every=16, gain=.5, cap=.25),
    "causal_short": dict(history=16, warmup=8, update_every=4, gain=.5, cap=.25),
}
# Exploratory engineering budgets, not externally validated requirements.
FPR_LIMIT=.05
MANIP_MIN=.95
REPLAY_MIN=.90
OUT = None


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha256(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def empirical_rank(ref, values):
    ref=np.sort(np.asarray(ref,dtype=float))
    return (np.searchsorted(ref,values,side="right")+.5)/(len(ref)+1)


def family(score):
    return "DTAAD" if score.startswith("DTAAD") else "PatchAD" if score.startswith("PatchAD") else "Statistical"


def trace_alerts(scores,ends,base,anchor,spec):
    """Predict at endpoint; accept score into history only AFTER that decision.

    Reset at nonconsecutive endpoints. Never accept an alerted score into history.
    Inputs do NOT include labels, trace identity, event onset, or future scores.
    """
    s=np.asarray(scores,dtype=float); t=np.asarray(ends,dtype=np.int64)
    if spec is None or len(s)<=spec["warmup"]:
        return s>base,0
    hist=deque(maxlen=spec["history"])
    alerts=np.zeros(len(s),dtype=bool)
    theta=float(base); segment_age=0; updates=0
    for i,x in enumerate(s):
        if i and t[i]-t[i-1]!=STEP:
            theta=float(base); hist.clear(); segment_age=0
        if segment_age%spec["update_every"]==0 and len(hist)>=spec["warmup"]:
            proposal=base+spec["gain"]*(float(np.median(hist))-anchor)
            theta=float(np.clip(proposal,(1-spec["cap"])*base,(1+spec["cap"])*base))
            updates+=1
        alerts[i]=x>theta
        if not alerts[i]:
            hist.append(float(x))
        segment_age+=1
    return alerts,updates


def verify_input_summary():
    summary=json.loads((ANALYSIS/"summary.json").read_text(encoding="utf-8"))
    require(summary["status"]=="PROVISIONAL_ANALYSIS_COMPLETED_GPU_REPLAY_PENDING",
            "Unexpected Phase 15B status")
    require(not summary["gpu_replay_verified"],"This script expects the documented provisional branch")
    require(summary["sensitivity"]["configs_with_summary_metric_changes"]==0
            and summary["sensitivity"]["event_outcomes_changed"]==0,
            "Phase 15B base substitution was not outcome-stable")
    files={"new_scores":CACHE/"rolling_score_bank.csv",
           "new_inventory":CACHE/"event_inventory.csv",
           "statistical_reference":CACHE/"statistical_reference.npz",
           "old_scores":OLD/"rolling_scores.csv",
           "old_inventory":OLD/"event_inventory.csv"}
    for key,path in files.items():
        require(sha256(path)==summary["input_sha256"][key],f"Input changed: {path.name}")
    print("[PASS] Phase 15B cache hashes match provisional analysis; GPU replay remains pending",flush=True)
    return summary,files


def load_data(files):
    dtype={"kind":"string","event":"string","partition":"string",
           "start_ns":"int64","end_ns":"int64","offset":"int64","onset_ns":"int64"}
    new=pd.read_csv(files["new_scores"],dtype=dtype)
    old=pd.read_csv(files["old_scores"],dtype=dtype,usecols=KEY+["DTAAD","PatchAD"])
    inv=pd.read_csv(files["new_inventory"],dtype={"kind":"string","event":"string","partition":"string","onset_ns":"int64"})
    require(len(new)==66280 and len(old)==64948,"Unexpected cache size")
    require(not new.duplicated(KEY).any() and not old.duplicated(KEY).any(),"Duplicate cache keys")
    inv=inv[inv.partition.eq("evaluation")].copy()
    require(inv.kind.value_counts().to_dict()=={"operational":6,"manipulation":180,"replay":180},
            "Unexpected evaluation inventory")
    require(not inv.duplicated(["kind","event"]).any(),"Duplicate evaluation events")
    merged=new.merge(old,on=KEY,how="left",suffixes=("","_archive"),indicator=True,validate="one_to_one")
    common=merged._merge.eq("both")
    require(int(common.sum())==len(old),"Archived common-window match failed")
    alt=new.copy()
    require(np.array_equal(merged[KEY].to_numpy(),new[KEY].to_numpy()),"Cache order changed")
    for model in ("DTAAD","PatchAD"):
        alt.loc[common,model]=merged.loc[common,model+"_archive"].to_numpy()
    del merged,old
    return new,alt,inv


def prepare_score(values,spec):
    first,second=spec
    cal=values[(values.partition=="calibration")&(values.kind=="normal")]
    val=values[values.partition=="evaluation"].sort_values(["kind","event","end_ns"]).reset_index(drop=True)
    require(len(cal)>100 and cal.end_ns.max()<val.start_ns.min(),"Chronological calibration separation failed")
    if second is None:
        ref=cal[first].to_numpy(dtype=float); score=val[first].to_numpy(dtype=float)
    else:
        ref=(empirical_rank(cal[first],cal[first])+empirical_rank(cal[second],cal[second]))/2
        score=(empirical_rank(cal[first],val[first])+empirical_rank(cal[second],val[second]))/2
    require(np.isfinite(ref).all() and np.isfinite(score).all(),"Nonfinite scores")
    meta=val[["kind","event","end_ns","onset_ns"]].copy()
    groups=[np.asarray(x,dtype=np.int64) for x in meta.groupby(["kind","event"],sort=False).indices.values()]
    return ref,score,meta,groups


def metric_rows(name,target,policy,theta,anchor,alerts,meta,inventory,updates,updated_traces):
    pred=meta.assign(alert=alerts)
    normal=pred[pred.kind=="normal"]
    row=dict(family=family(name),score=name,target_fpr=float(target),policy=policy,
             initial_threshold=theta,calibration_screened_median=anchor,
             normal_windows=len(normal),normal_fp=int(normal.alert.sum()),normal_fpr=float(normal.alert.mean()),
             threshold_updates=updates,updated_traces=updated_traces)
    details=[]
    for kind in KINDS:
        inv=inventory[inventory.kind==kind]
        g=pred[pred.kind==kind]
        post=g[g.end_ns>=g.onset_ns]
        hits=post[post.alert].groupby("event").end_ns.min().to_dict()
        covered=set(post.event)
        pre=g[g.end_ns<g.onset_ns]
        pre_events=set(pre[pre.alert].event)
        delays=[]
        for e in inv.itertuples():
            delay=(int(hits[e.event])-int(e.onset_ns))/1e9 if e.event in hits else np.nan
            if np.isfinite(delay):
                delays.append(delay)
            details.append(dict(score=name,target_fpr=target,policy=policy,kind=kind,event=e.event,
                                covered=e.event in covered,pre_alert=e.event in pre_events,delay_seconds=delay))
        row.update({kind+"_events":len(inv),kind+"_covered":len(covered),kind+"_detected":len(delays),
                    kind+"_recall":len(delays)/len(inv),kind+"_median_delay_seconds":
                    float(np.median(delays)) if delays else np.nan,
                    kind+"_pre_alert_events":len(pre_events),kind+"_pre_alert_windows":int(pre.alert.sum()),
                    kind+"_pre_windows":len(pre)})
    return row,details


def evaluate(values,inventory,branch):
    all_rows=[]; all_events=[]
    for name,spec in SPECS.items():
        ref,v,meta,groups=prepare_score(values,spec)
        ends=meta.end_ns.to_numpy(dtype=np.int64)
        print(branch,"|",name,flush=True)
        for target in TARGETS:
            theta=float(np.quantile(ref,1-target,method="higher"))
            require(theta>0,"Nonpositive starting threshold")
            anchor=float(np.median(ref[ref<=theta]))
            for policy,cfg in POLICIES.items():
                updates=0; updated_traces=0
                if cfg is None:
                    alerts=v>theta
                else:
                    alerts=np.zeros(len(v),dtype=bool)
                    for ix in groups:
                        a,u=trace_alerts(v[ix],ends[ix],theta,anchor,cfg)
                        alerts[ix]=a; updates+=u; updated_traces+=int(u>0)
                row,details=metric_rows(name,target,policy,theta,anchor,alerts,meta,inventory,updates,updated_traces)
                all_rows.append(row); all_events.extend(details)
    frame=pd.DataFrame(all_rows); detail=pd.DataFrame(all_events)
    require(len(frame)==len(SPECS)*len(TARGETS)*len(POLICIES),"Incomplete policy grid")
    require(len(detail)==len(frame)*len(inventory),"Incomplete event details")
    return frame,detail


def verify_fixed(frame,branch):
    filename=ANALYSIS/branch/"score_policy_comparison.csv"
    reference=pd.read_csv(filename)
    reference=reference[reference.score.isin(SPECS)].copy()
    fixed=frame[frame.policy=="fixed"].copy()
    m=fixed.merge(reference,on=["score","target_fpr"],suffixes=("_now","_15b"),validate="one_to_one")
    require(len(m)==36,"Missing 15B fixed-policy rows")
    cols=["normal_fpr","normal_windows","normal_fp","operational_covered","manipulation_covered","replay_covered"]
    for kind in KINDS:
        cols.extend([kind+"_events",kind+"_detected",kind+"_recall",kind+"_median_delay_seconds",kind+"_pre_alert_events"])
    for col in cols:
        require(np.allclose(m[col+"_now"].to_numpy(dtype=float),m[col+"_15b"].to_numpy(dtype=float),
                            rtol=1e-10,atol=1e-12,equal_nan=True),f"{branch}: fixed-policy mismatch {col}")
    require(np.allclose(m.initial_threshold,m.threshold,rtol=1e-10,atol=1e-12),"Fixed threshold mismatch")
    print("[PASS]",branch,"reproduced all 36 fixed-policy configurations",flush=True)


def eligible(frame):
    return frame[(frame.normal_fpr<=FPR_LIMIT)&(frame.manipulation_recall>=MANIP_MIN)&(frame.replay_recall>=REPLAY_MIN)].copy()


def sort_candidates(frame):
    f=frame.copy()
    f["pre_alert_events_total"]=sum(f[k+"_pre_alert_events"] for k in KINDS)
    return f.sort_values(["operational_detected","replay_detected","manipulation_detected",
                          "pre_alert_events_total","normal_fpr","operational_median_delay_seconds"],
                         ascending=[False,False,False,True,True,True])


def compare_pair(a,b,details,comparison):
    da=details[(details.score==a.score)&(details.target_fpr==a.target_fpr)&(details.policy==a.policy)]
    db=details[(details.score==b.score)&(details.target_fpr==b.target_fpr)&(details.policy==b.policy)]
    joined=da.merge(db,on=["kind","event"],suffixes=("_a","_b"),validate="one_to_one")
    require(len(joined)==366,"Comparison event identities differ")
    row=dict(comparison=comparison,family=a.family,score=a.score,adaptive_policy=a.policy,
             adaptive_target=a.target_fpr,fixed_target=b.target_fpr,
             adaptive_fpr=a.normal_fpr,fixed_fpr=b.normal_fpr,
             fpr_delta_percentage_points=(a.normal_fpr-b.normal_fpr)*100)
    no_losses=True; no_pre_increase=True; no_delay_worse=True; strict_gain=False
    for kind in KINDS:
        g=joined[joined.kind==kind]
        ahit=g.delay_seconds_a.notna(); bhit=g.delay_seconds_b.notna()
        shared=ahit&bhit
        delta=g.loc[shared,"delay_seconds_a"]-g.loc[shared,"delay_seconds_b"]
        gained=int((ahit&~bhit).sum()); lost=int((~ahit&bhit).sum())
        predelta=int(getattr(a,kind+"_pre_alert_events")-getattr(b,kind+"_pre_alert_events"))
        meddelta=float(delta.median()) if len(delta) else np.nan
        row.update({kind+"_adaptive_detected":int(ahit.sum()),kind+"_fixed_detected":int(bhit.sum()),
                    kind+"_gained":gained,kind+"_lost":lost,kind+"_shared":int(shared.sum()),
                    kind+"_paired_median_delay_delta_seconds":meddelta,kind+"_pre_alert_event_delta":predelta})
        no_losses &= lost==0
        no_pre_increase &= predelta<=0
        # Conservative paired delay requirement: no shared event made later.
        no_delay_worse &= bool((delta<=0).all())
        strict_gain |= bool(gained>0 or predelta<0 or (delta<0).any())
    strict_gain |= a.normal_fpr < b.normal_fpr-1e-12
    row["strict_improvement"]=bool(a.normal_fpr<=b.normal_fpr+1e-12 and no_losses and
                                   no_pre_increase and no_delay_worse and strict_gain)
    row["eligible_adaptive"]=bool(a.normal_fpr<=FPR_LIMIT and a.manipulation_recall>=MANIP_MIN and a.replay_recall>=REPLAY_MIN)
    return row


def compare_fixed(metrics,details):
    fixed=metrics[metrics.policy=="fixed"]
    adapt=metrics[metrics.policy!="fixed"]
    same=[]; matched=[]
    for a in adapt.itertuples(index=False):
        f=fixed[(fixed.score==a.score)&(fixed.target_fpr==a.target_fpr)]
        require(len(f)==1,"Same-target comparator missing")
        same.append(compare_pair(a,next(f.itertuples(index=False)),details,"same_calibration_target"))
        # Strongest fixed policy with no larger observed normal-candidate FPR.
        candidates=fixed[(fixed.score==a.score)&(fixed.normal_fpr<=a.normal_fpr+1e-12)]
        if len(candidates):
            b=next(sort_candidates(candidates).itertuples(index=False))
            matched.append(compare_pair(a,b,details,"fixed_at_or_below_adaptive_fpr"))
    return pd.DataFrame(same),pd.DataFrame(matched)


def sensitivity(a,ad,b,bd):
    keys=["score","target_fpr","policy"]
    m=a.merge(b,on=keys,suffixes=("_cached","_substitution"),validate="one_to_one")
    require(len(m)==len(a)==len(b),"Policy sensitivity grid mismatch")
    cols=["normal_fp"]+[k+x for k in KINDS for x in ["_detected","_pre_alert_events","_median_delay_seconds"]]
    different=np.zeros(len(m),dtype=bool)
    for col in cols:
        changed=~np.isclose(m[col+"_cached"].to_numpy(dtype=float),m[col+"_substitution"].to_numpy(dtype=float),
                            rtol=0,atol=1e-9,equal_nan=True)
        m[col+"_changed"]=changed; different|=changed
    m["summary_metric_changed"]=different
    d=ad.merge(bd,on=keys+["kind","event"],suffixes=("_cached","_substitution"),validate="one_to_one")
    require(len(d)==len(ad)==len(bd),"Event sensitivity grid mismatch")
    event_changed=(~np.isclose(d.delay_seconds_cached,d.delay_seconds_substitution,rtol=0,atol=1e-9,equal_nan=True)
                   |d.covered_cached.ne(d.covered_substitution).to_numpy()
                   |d.pre_alert_cached.ne(d.pre_alert_substitution).to_numpy())
    m.to_csv(OUT/"base_substitution_sensitivity.csv",index=False)
    d.loc[event_changed].to_csv(OUT/"changed_event_outcomes.csv",index=False)
    return dict(configurations_compared=len(m),configs_with_summary_changes=int(different.sum()),
                event_outcomes_compared=len(d),event_outcomes_changed=int(event_changed.sum()))


def main():
    global OUT
    OUT=R/"phase15c"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter()
    print("PHASE 15C | validation only | focused causal thresholds | CPU cache",flush=True)
    print("Exploratory results: Phase 15B GPU replay remains pending; no test access",flush=True)
    try:
        prior,files=verify_input_summary()
        new,alt,inv=load_data(files)
        frame,details=evaluate(new,inv,"corrected_cached")
        verify_fixed(frame,"corrected_cached")
        alternate,alt_details=evaluate(alt,inv,"archived_base_substitution")
        verify_fixed(alternate,"archived_base_substitution")
        frame.to_csv(OUT/"all_policy_metrics.csv",index=False)
        details.to_csv(OUT/"event_details.csv",index=False)
        alternate.to_csv(OUT/"archived_substitution_policy_metrics.csv",index=False)
        sens=sensitivity(frame,details,alternate,alt_details)
        same,matched=compare_fixed(frame,details)
        same.to_csv(OUT/"fixed_vs_adaptive_same_target.csv",index=False)
        matched.to_csv(OUT/"matched_budget_comparison.csv",index=False)
        shortlist=sort_candidates(eligible(frame))
        shortlist.to_csv(OUT/"exploratory_eligible.csv",index=False)
        if len(matched):
            wins=matched[matched.strict_improvement&matched.eligible_adaptive]
        else:
            wins=matched
        wins.to_csv(OUT/"matched_budget_strict_improvements.csv",index=False)
        print("\nBEST ELIGIBLE FIXED AND ADAPTIVE CANDIDATES (exploratory):",flush=True)
        display_cols=["family","score","policy","target_fpr","normal_fpr","operational_detected",
                      "operational_median_delay_seconds","manipulation_recall","replay_recall",
                      "replay_pre_alert_events","operational_pre_alert_events"]
        print(shortlist.groupby(["family","policy"],sort=False).head(1)[display_cols].to_string(index=False),flush=True)
        print("\nSame-target strict improvements:",int((same.strict_improvement&same.eligible_adaptive).sum()),flush=True)
        print("Matched-budget strict improvements:",len(wins),flush=True)
        if len(wins):
            print(wins[["score","adaptive_policy","adaptive_target","fixed_target","adaptive_fpr","fixed_fpr",
                        "operational_adaptive_detected","operational_fixed_detected",
                        "operational_paired_median_delay_delta_seconds","replay_adaptive_detected",
                        "replay_fixed_detected","replay_pre_alert_event_delta"]].head(12).to_string(index=False),flush=True)
        print("ARCHIVED BASE SUBSTITUTION SENSITIVITY:",sens,flush=True)
        summary=dict(status="PHASE15C_EXPLORATORY_COMPLETED_GPU_REPLAY_PENDING",
            configurations=len(frame),fixed_configs_reproduced=36,eligible_configs=len(shortlist),
            matched_budget_strict_improvements=len(wins),
            same_target_strict_improvements=int((same.strict_improvement&same.eligible_adaptive).sum()),
            sensitivity=sens,policies=POLICIES,score_specs=SPECS,targets=TARGETS,
            exploratory_budgets=dict(normal_fpr_limit=FPR_LIMIT,manipulation_recall_min=MANIP_MIN,replay_recall_min=REPLAY_MIN),
            source_cache=str(CACHE.relative_to(ROOT)),source_provisional=str(ANALYSIS.relative_to(ROOT)),
            source_input_sha256=prior["input_sha256"],runtime_seconds=time.perf_counter()-begin,
            limitations=[
                "Six validation operational events: candidate choice remains exploratory and prone to overfitting.",
                "No PyTorch replay; the 15B GPU audit is pending.",
                "Causal policy processes independent curated validation traces, not a mixed live stream.",
                "True labels used for offline reference and evaluation, not threshold inputs.",
                "Independent test and matched ESA benchmark comparison remain pending.",
                "Normal-candidate window FPR is not a certified false-alert rate for continuous operations.",
                "No final configuration chosen; strict comparisons require no lost detected events or worsened paired delay."
            ])
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("\nPHASE 15C EXPLORATORY COMPLETED",flush=True)
        print("Results:",OUT,flush=True)
    except Exception as exc:
        import traceback
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",str(exc),flush=True)
        raise SystemExit(1) from exc


if __name__=="__main__":
    main()
