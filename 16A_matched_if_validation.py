"""Phase 16A: matched rolling validation for the existing Isolation Forest.

Reconstruct exactly the corrected Phase 15B validation windows, verify their
metadata, save reusable inputs, and score the existing trained IF checkpoint.
No training or held-out test evaluation; no DL inference. The reusable
build_rolling_inputs function supports a later explicitly invoked test stage.
"""
from pathlib import Path
from datetime import datetime
from zipfile import ZipFile
import ast
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd
import joblib
import sklearn

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
CACHE=R/"phase15b"/"20261210_131911_732214"
REPLAY=R/"phase15b_recovery"/"20261215_062914_307429"
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
KEY=["kind","event","partition","offset"]
INV=["kind","event","partition","onset_ns"]
STEP=90_000_000_000
TARGETS=(.01,.03,.05,.10,.15,.20)
SOURCE_HASH="794afda619f9a7c0417c7d5bf4253593e5fea2093a0057c7ea9abe84254934a1"
OUT=None

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_metadata(path,columns):
    dtypes={k:"string" for k in ["kind","event","partition"]}
    dtypes.update({k:"int64" for k in columns if k.endswith("_ns") or k=="offset"})
    return pd.read_csv(path,usecols=columns,dtype=dtypes)[columns]

def build_rolling_inputs(split):
    """Same causal 90 s grid, 20 rows, corrected selected-channel overlap rule.

    Separate curated normal, official event and controlled-attack traces.
    Validation uses the original 40% chronological normal calibration cut.
    Test mode is reserved for a later independent test script, not Phase 16A.
    """
    require(split in ("validation","test"),"Invalid split")
    cfg=json.loads((R/"phase9a1/config.json").read_text(encoding="utf-8"))
    require(cfg["grid_seconds"]==90 and cfg["sequence_length"]==20,"Dataset settings changed")
    channels=cfg["channels"]
    require(channels==["channel_14","channel_21","channel_29"],"Unexpected observed channels")
    mean=np.array(cfg["scaler_mean"]); scale=np.array(cfg["scaler_scale"])
    require(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale>0).all(),"Invalid train scaler")
    with np.load(R/"phase9a1"/f"{split}_normal.npz",allow_pickle=False) as z:
        X=z["X"]; starts=z["start_ns"]; ends=z["end_ns"]
    expected=17868 if split=="validation" else 18262
    require(X.shape==(expected,20,3) and np.isfinite(X).all(),"Normal source shape mismatch")
    order=np.argsort(starts); X=X[order]; starts=starts[order]; ends=ends[order]
    require(((ends-starts)==19*STEP).all(),"Unexpected normal window duration")
    cut=np.sort(ends)[len(ends)*4//10-1] if split=="validation" else None
    parts=np.split(np.arange(len(X)),np.flatnonzero(starts[1:]!=ends[:-1]+STEP)+1)
    windows=[]; meta=[]; events=[]; excludes=[]
    def emit(values,times,kind,event,onset,partition):
        if len(values)<20:return
        w=np.lib.stride_tricks.sliding_window_view(values,20,axis=0).transpose(0,2,1)
        idx=np.flatnonzero(np.isfinite(w).all(axis=(1,2)))
        if not len(idx):return
        windows.append(np.ascontiguousarray(w[idx],dtype=np.float32))
        meta.extend((kind,event,partition,int(times[k]),int(times[k+19]),int(k),int(onset)) for k in idx)
    print("Building contiguous normal-candidate rolling inputs:",split,flush=True)
    for i,part in enumerate(parts):
        subsets=[("calibration",part[ends[part]<=cut]),("evaluation",part[starts[part]>cut])] if cut is not None else [("evaluation",part)]
        for partition,ids in subsets:
            if len(ids):
                v=X[ids].reshape(-1,3)
                ts=starts[ids[0]]+np.arange(len(v),dtype=np.int64)*STEP
                emit(v,ts,"normal",str(i),0,partition)
    del X,starts,ends,parts
    print("Normal rolling windows:",len(meta),flush=True)
    data=ROOT/"ESA-Mission1"
    labels=pd.read_csv(data/"labels.csv"); types=pd.read_csv(data/"anomaly_types.csv")
    for c in ["StartTime","EndTime"]:
        labels[c]=pd.to_datetime(labels[c],utc=True)
    labels=labels.merge(types[["ID","Category"]],on="ID",how="left",validate="many_to_one")
    selected=labels[(labels.Category.str.strip()=="Anomaly")&labels.Channel.isin(channels)]
    series={}
    for ch in channels:
        print("Reading raw telemetry:",ch,flush=True)
        with ZipFile(data/"channels"/f"{ch}.zip") as z:
            with z.open(ch) as f:
                raw=pd.read_pickle(f)
        s=pd.Series(pd.to_numeric(raw[ch],errors="coerce").to_numpy(dtype=np.float32),
                    index=pd.to_datetime(raw.index,utc=True)).sort_index()
        series[ch]=s.groupby(level=0).last() if s.index.has_duplicates else s
        del raw
    lo,hi=map(pd.Timestamp,cfg["split_boundaries"][split])
    def raw_grid(grid):
        cols=[]
        for ch in channels:
            local=series[ch].loc[grid[0]-pd.Timedelta(seconds=180):grid[-1]]
            cols.append(local.reindex(grid,method="ffill",tolerance=pd.Timedelta(seconds=180)).to_numpy())
        return ((np.column_stack(cols).astype(np.float64)-mean)/scale).astype(np.float32)
    print("Building official operational event inputs",flush=True)
    for eid,g in selected.groupby("ID"):
        onset=g.StartTime.min(); end=g.EndTime.max(); begin=onset-pd.Timedelta(seconds=1800)
        if begin<lo or end>hi:
            if onset<=hi and end>=lo:
                excludes.append(("operational",str(eid),"split_boundary_or_missing_prehistory"))
            continue
        partition="evaluation" if cut is None else ("calibration" if end.value<=cut else "evaluation" if begin.value>cut else None)
        if partition is None:
            excludes.append(("operational",str(eid),"crosses_calibration_boundary"));continue
        grid=pd.date_range(begin,end,freq="90s"); ts=grid.as_unit("ns").asi8
        v=raw_grid(grid)
        other=labels[(labels.ID!=eid)&labels.Channel.isin(channels)&(labels.StartTime<=end)&(labels.EndTime>=begin)]
        for r in other.itertuples():
            v[(grid>=r.StartTime)&(grid<=r.EndTime)]=np.nan
        events.append(("operational",str(eid),partition,onset.value))
        before=len(meta);emit(v,ts,"operational",str(eid),onset.value,partition)
        print(str(eid),partition,"windows",len(meta)-before,flush=True)
    with np.load(R/"phase9b"/f"{split}_attacks.npz",allow_pickle=False) as z:
        ax=z["X"]; ay=z["y"]; asts=z["target_start_ns"]; aends=z["target_end_ns"]
    print("Building controlled attack scenario inputs",flush=True)
    for i in np.flatnonzero(np.isin(ay,[2,3])):
        st=int(asts[i]);en=int(aends[i]);begin=st-19*STEP
        kind="manipulation" if ay[i]==2 else "replay"
        partition="evaluation" if cut is None else ("calibration" if en<=cut else "evaluation" if begin>cut else None)
        if partition is None or begin<lo.value or en>hi.value:
            excludes.append((kind,str(i),"split_or_calibration_boundary"));continue
        grid=pd.to_datetime(begin+np.arange(39,dtype=np.int64)*STEP,utc=True)
        if ((labels.StartTime<=grid[-1])&(labels.EndTime>=grid[0])).any():
            excludes.append((kind,str(i),"official_annotation_overlap"));continue
        v=raw_grid(grid);v[-20:]=ax[i]
        onset=st+12*STEP
        events.append((kind,str(i),partition,onset))
        emit(v,grid.as_unit("ns").asi8,kind,str(i),onset,partition)
    del series
    X=np.concatenate(windows,axis=0)
    frame=pd.DataFrame(meta,columns=META)
    for col in ["kind","event","partition"]:frame[col]=frame[col].astype("string")
    inv=pd.DataFrame(events,columns=INV)
    for col in ["kind","event","partition"]:inv[col]=inv[col].astype("string")
    exc=pd.DataFrame(excludes,columns=["kind","event","reason"])
    require(X.shape==(len(frame),20,3) and np.isfinite(X).all(),"Rolling input alignment failed")
    require(not frame.duplicated(KEY).any(),"Duplicate rolling keys")
    require(not inv.duplicated(INV[:3]).any(),"Duplicate event IDs")
    print("Built rolling windows:",len(frame),flush=True)
    return X,frame,inv,exc

def load_if():
    source=ROOT/"10A2c_temporal_features.py"
    text=source.read_text(encoding="utf-8-sig")
    require(hashlib.sha256(text.encode()).hexdigest()==SOURCE_HASH,"Isolation Forest feature source changed")
    tree=ast.parse(text)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="extract_temporal_features"]
    require(len(nodes)==1 and not nodes[0].decorator_list,"Invalid reviewed feature function")
    scope={"np":np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),"exec"),scope)
    folder=R/"phase10a/temporal_features"
    cfg=json.loads((folder/"best_configuration.json").read_text(encoding="utf-8"))
    path=folder/"best_isolation_forest.joblib"
    model=joblib.load(path) # Existing project-owned trusted checkpoint only.
    require(cfg["representation"]=="combined" and cfg["feature_count"]==102 and model.n_features_in_==102,
            "Unexpected selected Isolation Forest representation")
    return model,scope["extract_temporal_features"],cfg,path

def if_scores(model,extract,X,batch=8192,progress=False):
    out=[]
    for start in range(0,len(X),batch):
        x=X[start:start+batch]
        combined=np.concatenate([x.reshape(len(x),60),extract(x)],axis=1)
        require(combined.shape==(len(x),102),"Feature shape mismatch")
        out.append(-model.score_samples(combined))
        if progress:
            print(f"IF scored {min(start+batch,len(X)):,}/{len(X):,} windows",flush=True)
    s=np.concatenate(out)
    require(len(s)==len(X) and np.isfinite(s).all(),"Invalid IF scores")
    return s

def replay_archived_if(model,extract,cfg):
    # Match Phase 14B's established fixed-window replay before rolling scoring.
    with np.load(R/"phase9a1/validation_normal.npz",allow_pickle=False) as z:n=z["X"]
    with np.load(R/"phase9c/validation_official_anomalies.npz",allow_pickle=False) as z:o=z["X"]
    with np.load(R/"phase9b/validation_attacks.npz",allow_pickle=False) as z:a=z["X"];y=z["y"]
    groups=[n,o,a[y==2],a[y==3]]
    require([len(g) for g in groups]==[17868,388,300,300],"Original validation counts changed")
    x=np.concatenate(groups)
    labels=np.concatenate([np.full(len(g),i,dtype=int) for i,g in enumerate(groups)])
    s=if_scores(model,extract,x)
    archived=pd.read_csv(R/"phase10a/temporal_features/best_validation_scores.csv")
    require(np.array_equal(archived.label.to_numpy(),labels),"Archived IF label mismatch")
    close=np.isclose(s,archived.anomaly_score.to_numpy(dtype=float),rtol=1e-9,atol=1e-10)
    require(close.all(),f"Original IF replay differs in {int((~close).sum())} rows")
    pred=s>=cfg["threshold"]
    require(np.array_equal(pred,archived.prediction.to_numpy(dtype=bool)),"Original IF predictions differ")
    positive=labels!=0
    counts=dict(tp=int((pred&positive).sum()),fp=int((pred&~positive).sum()),
                tn=int((~pred&~positive).sum()),fn=int((~pred&positive).sum()))
    require(all(counts[k]==cfg[k] for k in counts),"Original IF replay confusion mismatch")
    print("[PASS] Archived IF fixed-window validation replay:",counts,flush=True)
    return counts

def eval_fixed(frame,inv,cal_ref):
    val=frame[frame.partition=="evaluation"]
    inventory=inv[inv.partition=="evaluation"]
    rows=[]; detail=[]
    for target in TARGETS:
        theta=float(np.quantile(cal_ref,1-target,method="higher"))
        pred=val.assign(alert=val.IsolationForest>theta)
        normal=pred[pred.kind=="normal"]
        row=dict(score="IsolationForest_combined",policy="fixed",target_fpr=target,initial_threshold=theta,
                 normal_windows=len(normal),normal_fp=int(normal.alert.sum()),normal_fpr=float(normal.alert.mean()))
        for kind in ["operational","manipulation","replay"]:
            e=inventory[inventory.kind==kind];g=pred[pred.kind==kind]
            pre=g[g.end_ns<g.onset_ns];post=g[g.end_ns>=g.onset_ns]
            detected=post[post.alert].groupby("event").end_ns.min().to_dict()
            covered=set(post.event);pre_events=set(pre[pre.alert].event)
            delays=[]
            for x in e.itertuples():
                delay=(int(detected[x.event])-int(x.onset_ns))/1e9 if x.event in detected else np.nan
                if np.isfinite(delay):delays.append(delay)
                detail.append(dict(score=row["score"],policy="fixed",target_fpr=target,kind=kind,event=x.event,
                                   covered=x.event in covered,pre_alert=x.event in pre_events,delay_seconds=delay))
            row.update({kind+"_events":len(e),kind+"_covered":len(covered),kind+"_detected":len(delays),
                        kind+"_recall":len(delays)/len(e) if len(e) else np.nan,
                        kind+"_median_delay_seconds":float(np.median(delays)) if delays else np.nan,
                        kind+"_pre_alert_events":len(pre_events),kind+"_pre_alert_windows":int(pre.alert.sum()),
                        kind+"_pre_windows":len(pre)})
        rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(detail)

def main():
    global OUT
    OUT=R/"phase16a"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter()
    print("PHASE 16A | matched Isolation Forest rolling validation | CPU | no training/test scoring",flush=True)
    try:
        recovery=json.loads((REPLAY/"summary.json").read_text(encoding="utf-8"))
        require(recovery["status"]=="PHASE15B_TARGETED_RECOVERY_COMPLETED","15B targeted replay not passed")
        require(recovery["targeted_replay"]["discrepant_common_rows_replayed"]==90
                and recovery["targeted_replay"]["new_operational_rows_replayed"]==1332,"Incomplete 15B recovery")
        for label,name in [("new_scores","rolling_score_bank.csv"),("new_inventory","event_inventory.csv")]:
            require(sha256(CACHE/name)==recovery["input_sha256"][label],f"Cache changed: {name}")
        model,extract,cfg,checkpoint=load_if()
        archived=replay_archived_if(model,extract,cfg)
        X,frame,inv,excluded=build_rolling_inputs("validation")
        old_meta=read_metadata(CACHE/"rolling_score_bank.csv",META)
        old_inv=read_metadata(CACHE/"event_inventory.csv",INV)
        pd.testing.assert_frame_equal(frame.reset_index(drop=True),old_meta.reset_index(drop=True),
                                      check_dtype=False,check_exact=True)
        pd.testing.assert_frame_equal(inv.reset_index(drop=True),old_inv.reset_index(drop=True),
                                      check_dtype=False,check_exact=True)
        require(len(frame)==66280,"Unexpected rolling validation count")
        print("[PASS] All 66,280 rolling inputs match 15B metadata and event inventory",flush=True)
        # Save reusable inputs and row-order manifest for later deterministic HPC benchmarking.
        np.savez_compressed(OUT/"validation_rolling_inputs.npz",X=X)
        frame.to_csv(OUT/"rolling_input_manifest.csv",index=False)
        inv.to_csv(OUT/"event_inventory.csv",index=False)
        excluded.to_csv(OUT/"excluded_scenarios.csv",index=False)
        print("Scoring optimized Isolation Forest in large CPU batches",flush=True)
        frame["IsolationForest"]=if_scores(model,extract,X,progress=True)
        frame.to_csv(OUT/"if_rolling_scores.csv",index=False)
        cal=frame[(frame.partition=="calibration")&(frame.kind=="normal")]
        evaluation=frame[frame.partition=="evaluation"]
        require(len(cal)>100 and cal.end_ns.max()<evaluation.start_ns.min(),"Calibration separation failed")
        metrics,details=eval_fixed(frame,inv,cal.IsolationForest.to_numpy())
        metrics.to_csv(OUT/"if_fixed_policy_comparison.csv",index=False)
        details.to_csv(OUT/"if_event_details.csv",index=False)
        eligible=metrics[(metrics.normal_fpr<=.05)&(metrics.manipulation_recall>=.95)&(metrics.replay_recall>=.90)].copy()
        # Same published Phase 15C eligibility budgets; if none, show best affordable
        # reference transparently rather than choosing from held-out test.
        pool=eligible.copy()
        if len(pool):status="ELIGIBLE"
        else:
            pool=metrics[metrics.normal_fpr<=.05].copy()
            if len(pool):status="NO_ELIGIBLE_POLICY_BEST_FPR_BUDGET_REFERENCE"
            else:
                pool=metrics[metrics.normal_fpr==metrics.normal_fpr.min()].copy()
                status="NO_FPR_BUDGET_POLICY_LOWEST_FPR_REFERENCE"
        pool["pre_alert_total"]=sum(pool[k+"_pre_alert_events"] for k in ["operational","manipulation","replay"])
        pool=pool.sort_values(["operational_detected","replay_detected","manipulation_detected","pre_alert_total",
                              "normal_fpr","operational_median_delay_seconds"],ascending=[False,False,False,True,True,True])
        chosen=pool.iloc[0].to_dict()
        chosen={k:(None if pd.isna(v) else v.item() if hasattr(v,"item") else v) for k,v in chosen.items()}
        policy=dict(status="PROPOSED_IF_BASELINE_FREEZE",eligibility_status=status,
                    source_validation_run=str(OUT.relative_to(ROOT)),model=str(checkpoint.relative_to(ROOT)),
                    representation="combined",feature_count=102,checkpoint_sha256=sha256(checkpoint),
                    feature_source_sha256=SOURCE_HASH,threshold_rule="score=-model.score_samples(features); alert if score > threshold",
                    calibration="same Phase 15B chronological normal-candidate calibration partition; higher quantile",
                    selected=chosen)
        (OUT/"recommended_if_policy.json").write_text(json.dumps(policy,indent=2,allow_nan=False),encoding="utf-8")
        cols=["target_fpr","normal_fpr","normal_fp","operational_detected","operational_median_delay_seconds",
              "manipulation_recall","replay_recall","manipulation_pre_alert_events","replay_pre_alert_events"]
        print("\nALL IF FIXED VALIDATION POLICIES",flush=True)
        print(metrics[cols].to_string(index=False),flush=True)
        print("\nRECOMMENDED IF:",status,flush=True)
        print(pd.DataFrame([chosen])[cols].to_string(index=False),flush=True)
        summary=dict(status="PHASE16A_MATCHED_IF_VALIDATION_COMPLETED",windows=len(frame),
            evaluation_normal_windows=int(evaluation.kind.eq("normal").sum()),original_if_replay=archived,
            source_cache_sha256=recovery["input_sha256"]["new_scores"],
            rolling_input_sha256=sha256(OUT/"validation_rolling_inputs.npz"),
            rolling_input_manifest_sha256=sha256(OUT/"rolling_input_manifest.csv"),
            if_checkpoint_sha256=sha256(checkpoint),eligible_policies=len(eligible),selected_policy=policy,
            sklearn_version=sklearn.__version__,runtime_seconds=time.perf_counter()-t,
            limitations=["Validation-only; no independent-test metrics.", "Curated independent scenario traces, not continuous live telemetry.",
                         "Normal candidates are not verified clean.", "No IF or DL retraining."])
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        print("\nPHASE 16A COMPLETED",flush=True);print("Results:",OUT,flush=True)
    except Exception as exc:
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",str(exc),flush=True);raise SystemExit(1) from exc

if __name__=="__main__":
    main()
