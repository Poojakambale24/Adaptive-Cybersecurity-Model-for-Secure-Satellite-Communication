"""Phase 16B: frozen independent Mission 1 rolling test evaluation.

Uses only already-selected model weights, training statistics and validation
calibration anchors. No test tuning, training, or model selection. Records all
predeclared primary and secondary conditions; no replacement of primary after
seeing test performance. Produces reusable inputs, scores and alert arrays.
"""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from collections import deque
import ast
import hashlib
import importlib.util
import json
import math
import time
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
CACHE=R/"phase15b"/"20261210_131911_732214"
REPLAY=R/"phase15b_recovery"/"20261215_062914_307429"
IFRUN=R/"phase16a"/"20261215_063559_970976"
C15=R/"phase15c"/"20261215_111608_763196"
FREEZE=ROOT/"15D_frozen_validation_config.json"
BATCH=128
STEP=90_000_000_000
KINDS=("operational","manipulation","replay")
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
DEVICE=torch.device("cuda")
EXPECTED_HASHES={
 "11A2_dtaad_model.py":"6f1fd0c624831bb465a42bf1144bc8ea2a7126a85672a187a0d0954a7f355fcf",
 "11A6_dtaad_advanced_optimization.py":"b503eca667ca8ec02fb6c0da67562a013452fab1624362de5d15e7bcc2071c5b",
 "11B2_patchad_model.py":"5f9669775c2737c038786737eabaf21648b7052a409ca5ccbbb1b9200c4980bc",
 "11B3_patchad_training_optimization.py":"c1ef696c6bf229c557c57afd0028e7d8ca0c5e6232fa43589dd08052e9e01a31",
 "13C_rolling_latency.py":"5fc771b7c80cadbcb65c185255b78dbddee9ee934bb7da8ea8f2463ee8bc2cd7",
}
OUT=None

def require(condition,message):
    if not condition:raise ValueError(message)

def sha256(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def plain(d):
    """Convert pandas/numpy scalars, NaN to JSON-safe native values."""
    return {k:(None if pd.isna(v) else v.item() if hasattr(v,"item") else v) for k,v in d.items()}

def load_helper():
    # Import the previously used helper only; its main is guarded, so no validation or test runs on import.
    path=ROOT/"16A_matched_if_validation.py"
    spec=importlib.util.spec_from_file_location("matched_if_stage16a",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def definitions(file,names,env=None):
    source=(ROOT/file).read_text(encoding="utf-8-sig")
    require(hashlib.sha256(source.encode()).hexdigest()==EXPECTED_HASHES[file],f"Reviewed source changed: {file}")
    nodes=[n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    require({n.name for n in nodes}==set(names) and all(not n.decorator_list for n in nodes),f"Invalid definitions: {file}")
    context=dict(torch=torch,nn=nn,F=F,np=np,math=math,DEVICE=DEVICE,BATCH=BATCH)
    context.update(env or {});exec(compile(ast.Module(body=nodes,type_ignores=[]),file,"exec"),context)
    return context

def checkpoint_metadata():
    recovery=read_json(REPLAY/"summary.json")
    require(recovery["status"]=="PHASE15B_TARGETED_RECOVERY_COMPLETED","Targeted GPU replay not passed")
    require(recovery["targeted_replay"]["discrepant_common_rows_replayed"]==90 and
            recovery["targeted_replay"]["new_operational_rows_replayed"]==1332,"Incomplete targeted replay")
    for key,name in [("new_scores","rolling_score_bank.csv"),("new_inventory","event_inventory.csv"),
                     ("statistical_reference","statistical_reference.npz")]:
        require(sha256(CACHE/name)==recovery["input_sha256"][key],f"Verified validation cache changed: {name}")
    for relative,h in recovery["targeted_replay"]["current_checkpoint_sha256"].items():
        require(sha256(ROOT/relative)==h,f"DL checkpoint changed: {relative}")
    frozen=read_json(FREEZE)
    require(frozen["status"]=="PROPOSED_VALIDATION_FROZEN_BEFORE_INDEPENDENT_TEST","Unexpected frozen configuration status")
    for filename,h in frozen["selection_data_sha256"].items():
        require(sha256(C15/filename)==h,f"Frozen selection evidence changed: {filename}")
    if_summary=read_json(IFRUN/"summary.json")
    require(if_summary["status"]=="PHASE16A_MATCHED_IF_VALIDATION_COMPLETED","Matched IF validation incomplete")
    model=ROOT/if_summary["selected_policy"]["model"]
    require(sha256(model)==if_summary["if_checkpoint_sha256"],"IF checkpoint changed")
    require(if_summary["source_cache_sha256"]==sha256(CACHE/"rolling_score_bank.csv"),"IF cache differs from corrected DL cache")
    require(if_summary["eligible_policies"]==0 and
            np.isclose(if_summary["selected_policy"]["selected"]["target_fpr"],.10),"Unexpected IF selection")
    configs=frozen["configurations"]
    require(len(configs)==11 and len({x["config_id"] for x in configs})==11,"Frozen policy list changed")
    # Add predeclared IF primary budget reference and two secondary higher-recall
    # references, all selected solely using Phase 16A validation metrics.
    if_table=pd.read_csv(IFRUN/"if_fixed_policy_comparison.csv")
    for cid,target,role in [
        ("IF_primary_budget_reference",.10,"primary low-FPR classical baseline; validation did not meet attack recall budgets"),
        ("IF_recall_reference",.15,"secondary higher-recall IF reference; validation FPR above budget"),
        ("IF_high_recall_reference",.20,"secondary maximum operational recall IF reference; validation FPR above budget")]:
        r=if_table[np.isclose(if_table.target_fpr,target,rtol=0,atol=1e-12)]
        require(len(r)==1,"Frozen IF threshold is absent")
        row=plain(r.iloc[0].to_dict())
        configs.append(dict(config_id=cid,role=role,score="IsolationForest",nominal_calibration_target=target,
                            policy="fixed",policy_parameters=None,initial_threshold=float(row["initial_threshold"]),
                            screened_calibration_median=None,score_spec={"primary":"IsolationForest","statistical_component":None},
                            validation_metrics=row))
    require(len({x["config_id"] for x in configs})==14,"Unexpected test-policy count")
    return recovery,if_summary,configs

def empirical_rank(ref,values):
    ref=np.sort(np.asarray(ref,dtype=float))
    return (np.searchsorted(ref,values,side="right")+.5)/(len(ref)+1)

def trace_alerts(scores,ends,base,anchor,parameters):
    s=np.asarray(scores,dtype=float);t=np.asarray(ends,dtype=np.int64)
    thresholds=np.full(len(s),base,dtype=float)
    if parameters is None or len(s)<=parameters["warmup"]:
        return s>base,thresholds,0
    alerts=np.zeros(len(s),dtype=bool);hist=deque(maxlen=parameters["history"])
    theta=float(base);age=0;updates=0
    for i,x in enumerate(s):
        if i and t[i]-t[i-1]!=STEP:
            theta=float(base);hist.clear();age=0
        if age%parameters["update_every"]==0 and len(hist)>=parameters["warmup"]:
            proposal=base+parameters["gain"]*(float(np.median(hist))-anchor)
            theta=float(np.clip(proposal,(1-parameters["cap"])*base,(1+parameters["cap"])*base));updates+=1
        thresholds[i]=theta
        alerts[i]=x>theta
        if not alerts[i]:hist.append(float(x))
        age+=1
    return alerts,thresholds,updates

def score_ref(cal,score_spec):
    first=score_spec["primary"];second=score_spec["statistical_component"]
    if second is None:return cal[first].to_numpy(dtype=float)
    return (empirical_rank(cal[first],cal[first])+empirical_rank(cal[second],cal[second]))/2

def score_values(cal,frame,score_spec):
    first=score_spec["primary"];second=score_spec["statistical_component"]
    if second is None:return frame[first].to_numpy(dtype=float)
    return (empirical_rank(cal[first],frame[first])+empirical_rank(cal[second],frame[second]))/2

def apply_policy(frame,cal,config):
    score=score_values(cal,frame,config["score_spec"])
    base=float(config["initial_threshold"])
    anchor=config["screened_calibration_median"]
    params=config["policy_parameters"]
    if params is None:
        alerts=score>base;thresholds=np.full(len(score),base,dtype=float);updates=0;traces=0
    else:
        ends=frame.end_ns.to_numpy(dtype=np.int64)
        alerts=np.zeros(len(score),dtype=bool);thresholds=np.empty(len(score),dtype=float)
        updates=0;traces=0
        for ix in frame.groupby(["kind","event"],sort=False).indices.values():
            ix=np.asarray(ix,dtype=np.int64)
            require(np.all(np.diff(ends[ix])>=0),"Nonchronological trace")
            a,th,u=trace_alerts(score[ix],ends[ix],base,float(anchor),params)
            alerts[ix]=a;thresholds[ix]=th;updates+=u;traces+=int(u>0)
    require(np.isfinite(score).all() and np.isfinite(thresholds).all(),"Invalid score or threshold")
    return score,alerts,thresholds,updates,traces

def measure(frame,inventory,alerts,config,updates=0,traces=0):
    pred=frame[["kind","event","end_ns","onset_ns"]].assign(alert=alerts)
    normal=pred[pred.kind=="normal"]
    require(len(normal)>0,"No normal-candidate windows")
    row=dict(config_id=config["config_id"],score=config["score"],policy=config["policy"],
             role=config["role"],target_fpr=config["nominal_calibration_target"],
             normal_windows=len(normal),normal_fp=int(normal.alert.sum()),
             normal_fpr=float(normal.alert.mean()),threshold_updates=updates,updated_traces=traces)
    details=[]
    for kind in KINDS:
        inv=inventory[inventory.kind==kind]
        g=pred[pred.kind==kind]
        pre=g[g.end_ns<g.onset_ns];post=g[g.end_ns>=g.onset_ns]
        hits=post[post.alert].groupby("event").end_ns.min().to_dict()
        covered=set(post.event);pre_events=set(pre[pre.alert].event)
        delays=[]
        for e in inv.itertuples():
            delay=(int(hits[e.event])-int(e.onset_ns))/1e9 if e.event in hits else np.nan
            if np.isfinite(delay):delays.append(delay)
            details.append(dict(config_id=config["config_id"],kind=kind,event=e.event,
                                covered=e.event in covered,detected=np.isfinite(delay),
                                pre_alert=e.event in pre_events,delay_seconds=delay))
        row.update({kind+"_events":len(inv),kind+"_covered":len(covered),kind+"_detected":len(delays),
                    kind+"_recall":len(delays)/len(inv) if len(inv) else np.nan,
                    kind+"_median_delay_seconds":float(np.median(delays)) if delays else np.nan,
                    kind+"_pre_alert_events":len(pre_events),kind+"_pre_alert_windows":int(pre.alert.sum()),
                    kind+"_pre_windows":len(pre)})
    # Explicit constructed-mixture window metrics: normal candidates + all
    # post-onset endpoints, excluding scenario prehistory from these counts.
    negative=pred.kind.eq("normal").to_numpy()
    positive=(pred.kind.ne("normal")&pred.end_ns.ge(pred.onset_ns)).to_numpy()
    tp=int((alerts&positive).sum());fn=int((~alerts&positive).sum())
    fp=int((alerts&negative).sum());tn=int((~alerts&negative).sum())
    row.update(window_tp=tp,window_fp=fp,window_tn=tn,window_fn=fn,
               window_precision=tp/(tp+fp) if tp+fp else 0.,window_recall=tp/(tp+fn) if tp+fn else np.nan,
               window_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return row,details

def verify_calibration_and_validation(configs):
    dtype={"kind":"string","event":"string","partition":"string"}
    val=pd.read_csv(CACHE/"rolling_score_bank.csv",dtype=dtype)
    ifval=pd.read_csv(IFRUN/"if_rolling_scores.csv",dtype=dtype)
    pd.testing.assert_frame_equal(val[META],ifval[META],check_dtype=False,check_exact=True)
    val["IsolationForest"]=ifval.IsolationForest.to_numpy()
    cal=val[(val.kind=="normal")&(val.partition=="calibration")].copy()
    ev=val[val.partition=="evaluation"].sort_values(["kind","event","end_ns"]).reset_index(drop=True)
    inventory=pd.read_csv(CACHE/"event_inventory.csv",dtype=dtype)
    inventory=inventory[inventory.partition=="evaluation"]
    require(len(cal)>100 and cal.end_ns.max()<ev.start_ns.min(),"Invalid fixed calibration")
    for c in configs:
        ref=score_ref(cal,c["score_spec"])
        theta=float(np.quantile(ref,1-c["nominal_calibration_target"],method="higher"))
        require(np.isclose(theta,c["initial_threshold"],rtol=1e-10,atol=1e-12),
                f"{c['config_id']}: frozen threshold mismatch")
        if c["screened_calibration_median"] is not None:
            anchor=float(np.median(ref[ref<=theta]))
            require(np.isclose(anchor,c["screened_calibration_median"],rtol=1e-10,atol=1e-12),
                    f"{c['config_id']}: frozen anchor mismatch")
        _,alerts,_,up,tr=apply_policy(ev,cal,c)
        row,_=measure(ev,inventory,alerts,c,up,tr)
        expected=c["validation_metrics"]
        compare=["normal_windows","normal_fp","normal_fpr","operational_detected","manipulation_detected","replay_detected",
                 "operational_pre_alert_events","manipulation_pre_alert_events","replay_pre_alert_events",
                 "operational_median_delay_seconds","manipulation_median_delay_seconds","replay_median_delay_seconds"]
        for k in compare:
            a=row[k];b=expected[k]
            require(np.isclose(a,np.nan if b is None else b,rtol=1e-10,atol=1e-12,equal_nan=True),
                    f"{c['config_id']}: validation {k} does not match frozen evidence: {a} vs {b}")
    print("[PASS] All 14 frozen thresholds and validation outcome summaries reproduced",flush=True)
    # Save only calibration scores needed for reproduction, excluding test data.
    cal[["DTAAD","PatchAD","stat_shift","stat_level","IsolationForest"]].to_csv(OUT/"frozen_calibration_reference.csv",index=False)
    return cal

def load_scoring_models():
    a=definitions("11A2_dtaad_model.py",["CausalConv1d","TemporalBlock","TemporalAttentionBranch"])
    p=definitions("11B2_patchad_model.py",["TemporalPositionEncoding","AxisMixer","DualViewMixer",
        "PatchScaleEncoder","SatellitePatchAD","symmetric_kl","anomaly_components"])
    d=definitions("11A6_dtaad_advanced_optimization.py",["AdvancedSatelliteDTAAD","extract_errors"],
        dict(Branch=a["TemporalAttentionBranch"]))
    b=definitions("11B3_patchad_training_optimization.py",["extract_scores"],dict(arch=SimpleNamespace(**p)))
    df=R/"phase11a/advanced_optimization/V4_H5_MSE";pf=R/"phase11b/training_optimization/P5_DENOISING"
    dm=d["AdvancedSatelliteDTAAD"](hidden=32,horizon=5).to(DEVICE)
    pm=p["SatellitePatchAD"](steps=20,channels=3,patch_sizes=(2,4,5),hidden=32,depth=2,dropout=.05).to(DEVICE)
    for m,f in [(dm,df),(pm,pf)]:
        m.load_state_dict(torch.load(f/"model.pt",map_location="cpu",weights_only=True),strict=True)
        m.eval()
    with np.load(df/"training_score_reference.npz",allow_pickle=False) as z:
        q=z["error_q95"]
        require(z["error_names"].tolist()==["forecast_mean","forecast_max","reconstruction_mean","reconstruction_max",
                "masked_reconstruction_mean","masked_reconstruction_max","combined_mean","combined_max","channel_max"],
                "DTAAD score reference order changed")
    pq=read_json(pf/"score_reference.json")
    with np.load(CACHE/"statistical_reference.npz",allow_pickle=False) as z:
        sc=z["shift_center"];ss=z["shift_scale"];lc=z["level_center"];ls=z["level_scale"]
    def score(X):
        X=np.ascontiguousarray(X,dtype=np.float32)
        e=d["extract_errors"](dm,X,5);v=b["extract_scores"](pm,X)
        dn=np.log1p(np.maximum(e,0)/np.maximum(q,1e-8))
        pn={k:np.log1p(np.maximum(v[k],0)/max(pq[k],1e-8)) for k in v}
        ds=(dn[:,0]+dn[:,4])/2
        ps=(pn["discrepancy_mean"]+pn["reconstruction_mean"]+pn["projection_mean"])/3
        x=X.astype(np.float64);diff=np.diff(x,axis=1)
        sf=np.concatenate([np.abs(x[:,-5:].mean(axis=1)-x[:,:15].mean(axis=1)),
                           np.abs(x[:,10:].mean(axis=1)-x[:,:10].mean(axis=1)),
                           np.abs(diff[:,-5:]).mean(axis=1)],axis=1)
        lf=np.concatenate([x.mean(axis=1),x.std(axis=1),x.min(axis=1),x.max(axis=1),
                           np.abs(diff).mean(axis=1)],axis=1)
        shift=np.max(np.maximum((sf-sc)/ss,0),axis=1)
        level=np.mean(np.abs((lf-lc)/ls),axis=1)
        result=np.column_stack([ds,ps,shift,level])
        require(np.isfinite(result).all(),"Nonfinite DL/stat score")
        return result
    return score

def score_test_traces(X,frame,score):
    out=np.empty((len(X),4),dtype=float);seen=np.zeros(len(X),dtype=bool);done=0;next_log=0
    groups=frame.groupby(["kind","event","partition"],sort=False).indices
    print("Scoring",len(X),"test windows in",len(groups),"separate traces using original batch layout",flush=True)
    start=time.perf_counter()
    for n,ix in enumerate(groups.values(),start=1):
        ix=np.asarray(ix,dtype=np.int64)
        require(np.all(np.diff(frame.iloc[ix].offset.to_numpy())>0),"Unexpected trace order")
        for j in range(0,len(ix),4096):
            selected=ix[j:j+4096];out[selected]=score(X[selected]);seen[selected]=True
            done+=len(selected)
        if done>=next_log or n==len(groups):
            torch.cuda.synchronize()
            print(f"DL scored {done:,}/{len(X):,} windows | {n:,}/{len(groups):,} traces | {time.perf_counter()-start:.1f}s",flush=True)
            next_log=done+max(1000,len(X)//20)
    require(seen.all() and np.isfinite(out).all(),"Incomplete test scoring")
    return out

def main():
    global OUT
    OUT=R/"phase16b"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter()
    print("PHASE 16B | INDEPENDENT HELD-OUT MISSION 1 TEST | frozen models and thresholds",flush=True)
    try:
        require(torch.cuda.is_available(),"CUDA unavailable")
        recovery,if_summary,configs=checkpoint_metadata()
        helper=load_helper()
        if_model,if_extract,_,if_path=helper.load_if()
        require(sha256(if_path)==if_summary["if_checkpoint_sha256"],"Loaded IF checkpoint differs")
        cal=verify_calibration_and_validation(configs)
        score=load_scoring_models()
        # Record full configuration and hashes before any test input construction.
        plan=dict(status="FROZEN_BEFORE_TEST",phase15d_sha256=sha256(FREEZE),
                  phase16a_policy_sha256=sha256(IFRUN/"recommended_if_policy.json"),
                  phase15b_replay_sha256=sha256(REPLAY/"summary.json"),
                  phase15c_policy_sha256=sha256(C15/"all_policy_metrics.csv"),
                  phase16a_source_sha256=sha256(ROOT/"16A_matched_if_validation.py"),
                  score_reference_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [
                      R/"phase11a/advanced_optimization/V4_H5_MSE/training_score_reference.npz",
                      R/"phase11b/training_optimization/P5_DENOISING/score_reference.json",
                      CACHE/"statistical_reference.npz",OUT/"frozen_calibration_reference.csv"]},
                  configs=configs,torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
                  notes=["No test calibration or tuning. Report every predeclared condition.",
                         "IF .10 primary budget reference and .15/.20 higher-recall secondary references frozen on validation.",
                         "Binary window mixture excludes pre-onset contextual windows, reports them separately."])
        (OUT/"frozen_test_policy_config.json").write_text(json.dumps(plan,indent=2,allow_nan=False),encoding="utf-8")
        print("[PASS] Configuration recorded before test access",flush=True)
        X,frame,inv,excluded=helper.build_rolling_inputs("test")
        require(frame.partition.eq("evaluation").all() and inv.partition.eq("evaluation").all(),"Unexpected test partition")
        require(not frame.duplicated(["kind","event","partition","offset"]).any(),"Duplicate test score keys")
        print("Test eligible event inventory:",inv.kind.value_counts().to_dict(),flush=True)
        print("Test exclusions:",excluded.reason.value_counts().to_dict(),flush=True)
        np.savez_compressed(OUT/"test_rolling_inputs.npz",X=X)
        frame.to_csv(OUT/"test_input_manifest.csv",index=False)
        inv.to_csv(OUT/"test_event_inventory.csv",index=False)
        excluded.to_csv(OUT/"test_excluded_scenarios.csv",index=False)
        start=time.perf_counter()
        dl=score_test_traces(X,frame,score)
        dl_runtime=time.perf_counter()-start
        frame[["DTAAD","PatchAD","stat_shift","stat_level"]]=dl
        start=time.perf_counter()
        frame["IsolationForest"]=helper.if_scores(if_model,if_extract,X,progress=True)
        if_runtime=time.perf_counter()-start
        frame.to_csv(OUT/"test_score_bank.csv",index=False)
        rows=[];details=[];all_alerts=[];all_thresholds=[]
        primary_ids={"IF_primary_budget_reference","DTAAD_adaptive_primary","PatchAD_fixed_primary","Statistical_fixed_reference"}
        primary=frame[META].copy()
        for c in configs:
            values,alerts,thresholds,updates,traces=apply_policy(frame,cal,c)
            row,detail=measure(frame,inv,alerts,c,updates,traces)
            rows.append(row);details.extend(detail);all_alerts.append(alerts);all_thresholds.append(thresholds)
            if c["config_id"] in primary_ids:
                prefix=c["config_id"]
                primary[prefix+"_score"]=values
                primary[prefix+"_threshold"]=thresholds
                primary[prefix+"_alert"]=alerts.astype(np.int8)
        table=pd.DataFrame(rows)
        table.to_csv(OUT/"test_policy_metrics.csv",index=False)
        pd.DataFrame(details).to_csv(OUT/"test_event_details.csv",index=False)
        np.savez_compressed(OUT/"test_policy_alerts.npz",config_ids=np.asarray([c["config_id"] for c in configs]),
                            alerts=np.asarray(all_alerts,dtype=bool),thresholds=np.asarray(all_thresholds,dtype=float))
        primary.to_csv(OUT/"primary_trace_outputs.csv",index=False)
        primary_metrics=table[table.config_id.isin(primary_ids)]
        primary_metrics.to_csv(OUT/"primary_test_metrics.csv",index=False)
        cols=["config_id","normal_fpr","window_precision","window_recall","window_f1","operational_detected",
              "operational_events","operational_median_delay_seconds","manipulation_recall","replay_recall","replay_pre_alert_events"]
        print("\nPRIMARY HELD-OUT TEST RESULTS",flush=True)
        print(primary_metrics[cols].to_string(index=False),flush=True)
        print("\nALL PREDECLARED TEST CONDITIONS",flush=True)
        print(table[["config_id","normal_fpr","operational_detected","operational_events",
                     "operational_median_delay_seconds","manipulation_recall","replay_recall"]].to_string(index=False),flush=True)
        summary=dict(status="PHASE16B_INDEPENDENT_TEST_COMPLETED",
            input_windows=len(X),normal_candidate_windows=int(frame.kind.eq("normal").sum()),
            events={k:int(v) for k,v in inv.kind.value_counts().to_dict().items()},
            excluded_scenarios={k:int(v) for k,v in excluded.reason.value_counts().to_dict().items()},
            frozen_conditions=len(configs),scoring_seconds=dict(dl_stat_trace_scoring=dl_runtime,if_scoring=if_runtime),
            test_input_sha256=sha256(OUT/"test_rolling_inputs.npz"),
            test_manifest_sha256=sha256(OUT/"test_input_manifest.csv"),
            test_alerts_sha256=sha256(OUT/"test_policy_alerts.npz"),
            runtime_seconds=time.perf_counter()-begin,
            limitations=["One held-out Mission 1 partition; three channels, 90-second grid, 20-step window.",
              "No test retraining/calibration or test-driven policy selection.",
              "Normal candidates not independently verified clean; rolling windows and event traces are correlated.",
              "Combined window metrics use constructed normal-candidate + post-onset anomaly mixture, not real mission prevalence.",
              "Median delay calculated only among detected events; misses and coverage separately reported.",
              "Pre-onset alerts separately reported; no claim that all pre-event readings are clean.",
              "Simulated offline attacks do not establish real cyberattack attribution.",
              "Trace scoring runtime is not an HPC speedup benchmark; matched timed workloads still pending.",
              "Formal matched ESA benchmark and cross-mission generalization pending."])
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        print("\nPHASE 16B COMPLETED",flush=True);print("Results:",OUT,flush=True)
    except Exception as exc:
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",str(exc),flush=True);raise SystemExit(1) from exc

if __name__=="__main__":
    main()
