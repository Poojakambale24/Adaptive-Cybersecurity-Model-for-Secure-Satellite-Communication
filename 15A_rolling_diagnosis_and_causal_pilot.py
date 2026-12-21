"""Phase 15A: diagnose missed events and pilot label-independent recalibration.
Validation cache only. No training, no checkpoint changes, no test access.

Important: cached traces are separately curated normal, operational and attack
scenarios, not a continuous mixed live stream. Labels are used for offline
calibration, trace identity, and evaluation only, never in the online threshold
function. This is an exploratory pilot, not an independent test or deployment.
"""
from collections import deque
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SRC=R/"phase13c"
OUT=R/"phase15a"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
STEP=90_000_000_000
MODELS=("DTAAD","PatchAD")
TARGETS=(.01,.03,.05,.10,.15,.20)
KEYS=["kind","event"]
FIELDS=["kind","event","partition","start_ns","end_ns","offset","onset_ns",*MODELS]

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_inputs():
    s=pd.read_csv(SRC/"rolling_scores.csv",dtype={"event":str})
    ev=pd.read_csv(SRC/"event_inventory.csv",dtype={"event":str})
    d=pd.read_csv(R/"phase13c2/event_details.csv",dtype={"event":str})
    require(set(FIELDS)<=set(s),"Rolling cache columns missing")
    require(s.partition.isin(["calibration","evaluation"]).all(),"Unexpected partition")
    require(np.isfinite(s[list(MODELS)].to_numpy()).all(),"Nonfinite scores")
    require((s[list(MODELS)]>=0).all().all(),"Negative scores")
    require((s.end_ns-s.start_ns==19*STEP).all(),"Window duration mismatch")
    require(not s.duplicated(["partition",*KEYS,"offset"]).any(),"Duplicate trace offsets")
    require(not ev.duplicated(["partition",*KEYS]).any(),"Duplicate event inventory")
    cal=s[(s.partition=="calibration")&(s.kind=="normal")].copy()
    val=s[s.partition=="evaluation"].copy()
    require(len(cal)>100 and len(val)>0,"Insufficient calibration/evaluation")
    require(cal.end_ns.max()<val.start_ns.min(),"Calibration-normal/evaluation temporal overlap")
    inventory=ev[ev.partition=="evaluation"].copy()
    annotated=val[val.kind!="normal"].merge(inventory,on=KEYS,suffixes=("_score","_inventory"),
        how="left",validate="many_to_one")
    require(annotated.onset_ns_inventory.notna().all(),"A score trace lacks inventory")
    require(np.array_equal(annotated.onset_ns_score.to_numpy(),annotated.onset_ns_inventory.to_numpy()),"Onset mismatch")
    return s,ev,d,cal,val,inventory

def diagnostic(cal,val,inventory,details):
    records=[]
    for e in inventory[inventory.kind=="operational"].itertuples():
        trace=val[(val.kind==e.kind)&(val.event==e.event)]
        post=trace[trace.end_ns>=e.onset_ns]
        for model in MODELS:
            archive=details[(details.model==model)&(details.kind==e.kind)&(details.event==e.event)]
            ref=np.sort(cal[model].to_numpy())
            raw=post[model].to_numpy()
            row=dict(model=model,event=e.event,onset_ns=int(e.onset_ns),cached_windows=len(trace),
                     post_onset_windows=len(post),prior_configs=len(archive),
                     prior_detected_configs=int(archive.delay_seconds.notna().sum()),
                     prior_covered_configs=int(archive.covered.sum()),
                     min_delay_prior_seconds=archive.delay_seconds.min(),
                     coverage_status="COVERED" if len(post) else "NO_ELIGIBLE_WINDOW")
            if len(raw):
                row.update(max_score=float(raw.max()),median_score=float(np.median(raw)),
                  max_score_calibration_percentile=100*np.searchsorted(ref,raw.max(),side="right")/len(ref),
                  fraction_above_cal_q95=float((raw>np.quantile(ref,.95,method="higher")).mean()),
                  fraction_above_cal_q80=float((raw>np.quantile(ref,.8,method="higher")).mean()))
            records.append(row)
    out=pd.DataFrame(records)
    out.to_csv(OUT/"operational_diagnosis.csv",index=False)
    print(out.to_string(index=False),flush=True)
    return out

def raw_coverage(diagnosis):
    """Investigate uncovered operational events with exactly the old raw-grid rules.
    Data are original, local trusted ESA files. No data are changed.
    """
    ids=diagnosis.loc[diagnosis.coverage_status=="NO_ELIGIBLE_WINDOW","event"].unique()
    if not len(ids):
        return []
    cfg=json.loads((R/"phase9a1/config.json").read_text())
    channels=cfg["channels"]
    root=ROOT/"ESA-Mission1"
    labels=pd.read_csv(root/"labels.csv")
    types=pd.read_csv(root/"anomaly_types.csv")
    for c in ["StartTime","EndTime"]:
        labels[c]=pd.to_datetime(labels[c],utc=True)
    labels=labels.merge(types[["ID","Category"]],on="ID",how="left",validate="many_to_one")
    selected=labels[(labels.Category.str.strip()=="Anomaly")&labels.Channel.isin(channels)]
    windows={}
    for eid in ids:
        g=selected[selected.ID.astype(str)==eid]
        require(len(g)>0,f"Raw label missing for {eid}")
        onset=g.StartTime.min()
        end=g.EndTime.max()
        grid=pd.date_range(onset-pd.Timedelta(seconds=1800),end,freq="90s")
        windows[eid]=(onset,end,grid,[])
    for ch in channels:
        print("Checking coverage of",ch,flush=True)
        with ZipFile(root/"channels"/f"{ch}.zip") as z:
            with z.open(ch) as f:
                raw=pd.read_pickle(f)
        sr=pd.Series(pd.to_numeric(raw[ch],errors="coerce").to_numpy(dtype=np.float32),
                     index=pd.to_datetime(raw.index,utc=True)).sort_index()
        del raw
        if sr.index.has_duplicates:
            sr=sr.groupby(level=0).last()
        for eid,(onset,end,grid,cols) in windows.items():
            local=sr.loc[grid[0]-pd.Timedelta(seconds=180):grid[-1]]
            cols.append(local.reindex(grid,method="ffill",tolerance=pd.Timedelta(seconds=180)).to_numpy())
        del sr
    results=[]
    for eid,(onset,end,grid,cols) in windows.items():
        values=np.column_stack(cols)
        good=np.isfinite(values).all(axis=1)
        other=labels[(labels.ID.astype(str)!=eid)&(labels.StartTime<=end)&(labels.EndTime>=grid[0])]
        mask=np.zeros(len(grid),dtype=bool)
        mask_selected=np.zeros(len(grid),dtype=bool)
        for r in other.itertuples():
            affected=(grid>=r.StartTime)&(grid<=r.EndTime)
            mask|=affected
            if r.Channel in channels:
                mask_selected|=affected
        def count(good):
            if len(good)<20:return 0
            eligible=np.asarray(grid[19:]>=onset)
            v=np.lib.stride_tricks.sliding_window_view(good,20).all(axis=1)
            return int((v&eligible).sum())
        rec=dict(event=eid,onset=str(onset),end=str(end),grid_readings=len(grid),
             missing_by_channel={ch:int((~np.isfinite(values[:,i])).sum()) for i,ch in enumerate(channels)},
             invalid_or_stale_rows=int((~good).sum()),other_label_rows=len(other),
             other_label_ids=sorted(other.ID.astype(str).unique().tolist()),
             rows_masked_all_channels=int(mask.sum()),rows_masked_selected_channels=int(mask_selected.sum()),
             valid_post_windows_before_other_label_mask=count(good),
             valid_post_windows_after_all_channel_mask=count(good&~mask),
             valid_post_windows_after_selected_channel_mask=count(good&~mask_selected))
        results.append(rec)
    return results

def attack_onset_check(inventory):
    """Verify cached attack trace onset against saved paired controls.
    Intended onset is step 12 in Phase 13C; flag any pre-onset change.
    Does not infer the attack generator's intent from unchanged readings.
    """
    with np.load(R/"phase9b/validation_attacks.npz",allow_pickle=False) as z:
        x=z["X"]; y=z["y"]; starts=z["target_start_ns"]; ends=z["target_end_ns"]
    controls={}
    for i in np.flatnonzero(y==0):
        controls.setdefault((int(starts[i]),int(ends[i])),[]).append(i)
    rows=[]
    for e in inventory[inventory.kind.isin(["manipulation","replay"])].itertuples():
        i=int(e.event)
        expected=2 if e.kind=="manipulation" else 3
        require(0<=i<len(x) and y[i]==expected,"Attack inventory/source mismatch")
        candidates=controls.get((int(starts[i]),int(ends[i])),[])
        require(int(e.onset_ns)==int(starts[i])+12*STEP,"Cached attack onset mismatch")
        row=dict(kind=e.kind,event=e.event,pair_count=len(candidates),
                 cached_onset_step=12,first_changed_step=None,pre_onset_change=None)
        if len(candidates)==1:
            changed=np.any(x[i]!=x[candidates[0]],axis=1)
            indexes=np.flatnonzero(changed)
            row.update(first_changed_step=int(indexes[0]) if len(indexes) else None,
                       pre_onset_change=bool(changed[:12].any()))
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"attack_onset_check.csv",index=False)
    rec=dict(events=len(df),unique_paired=int(df.pair_count.eq(1).sum()),
             pre_onset_change=int(df.pre_onset_change.eq(True).sum()),
             no_changed_readings=int((df.pair_count.eq(1)&df.first_changed_step.isna()).sum()))
    print("ATTACK ONSET:",rec,flush=True)
    return rec

def threshold_trace(scores,ends,base,anchor,adaptive):
    """No labels, onsets, event classes or future scores accepted by this function.
    At each endpoint decide first, then update with current non-alert score.
    Reset on missing 90s steps; recent screened median tracks slow score drift.
    Bound adjustment to +/-25% of initial threshold. Exploratory fixed constants.
    """
    scores=np.asarray(scores,dtype=float)
    ends=np.asarray(ends,dtype=np.int64)
    alerts=np.zeros(len(scores),dtype=bool)
    thresholds=np.full(len(scores),base,dtype=float)
    hist=deque(maxlen=128)
    theta=base
    updated=0
    for i,x in enumerate(scores):
        if i and ends[i]-ends[i-1]!=STEP:
            theta=base
            hist.clear()
        if adaptive and i%16==0 and len(hist)>=32:
            proposal=base+0.5*(float(np.median(hist))-anchor)
            theta=float(np.clip(proposal,.75*base,1.25*base))
            updated+=1
        thresholds[i]=theta
        alerts[i]=x>theta
        if adaptive and not alerts[i]:
            hist.append(float(x))
    return alerts,thresholds,updated

def evaluate(cal,val,inventory):
    # Each cached scenario is an independent replay; do not mix counterfactual
    # attack copies into the normal time line. Reset state at each trace start.
    val=val.sort_values([*KEYS,"end_ns"]).reset_index(drop=True)
    groups=[np.asarray(ix,dtype=int) for ix in val.groupby(KEYS,sort=False).indices.values()]
    rows=[]; details=[]
    for model in MODELS:
        ref=cal[model].to_numpy()
        model_scores=val[model].to_numpy()
        end_times=val.end_ns.to_numpy(dtype=np.int64)
        for target in TARGETS:
            base=float(np.quantile(ref,1-target,method="higher"))
            require(base>0,"Non-positive threshold: inspect score distribution")
            accepted=ref[ref<=base]
            anchor=float(np.median(accepted))
            for policy in ["fixed","causal_screened_median"]:
                adaptive=policy!="fixed"
                alerts=np.zeros(len(val),dtype=bool)
                thresholds=np.full(len(val),base,dtype=float)
                updates=0
                updated_traces=0
                for ix in groups:
                    a,t,u=threshold_trace(model_scores[ix],
                           end_times[ix],base,anchor,adaptive)
                    alerts[ix]=a; thresholds[ix]=t
                    updates+=u
                    updated_traces+=int(u>0)
                normal=val.kind.eq("normal").to_numpy()
                row=dict(model=model,stride=1,policy=policy,target_fpr=target,
                    initial_threshold=base,normal_fpr=float(alerts[normal].mean()),
                    normal_windows=int(normal.sum()),normal_false_alert_windows=int(alerts[normal].sum()),
                    threshold_updates=updates,traces_with_updates=updated_traces,total_traces=len(groups),
                    min_threshold=float(thresholds.min()),max_threshold=float(thresholds.max()))
                pred=val.assign(alert=alerts)
                for kind in ["operational","manipulation","replay"]:
                    inv=inventory[inventory.kind==kind]
                    g=pred[pred.kind==kind]
                    post=g[g.end_ns>=g.onset_ns]
                    first=post[post.alert].groupby("event").end_ns.min().to_dict()
                    pre_events=set(g.loc[(g.end_ns<g.onset_ns)&g.alert,"event"])
                    covered=set(post.event)
                    delays=[]
                    for e in inv.itertuples():
                        delay=(int(first[e.event])-int(e.onset_ns))/1e9 if e.event in first else np.nan
                        if np.isfinite(delay):delays.append(delay)
                        details.append(dict(model=model,policy=policy,target_fpr=target,kind=kind,event=e.event,
                                            covered=e.event in covered,pre_alert=e.event in pre_events,delay_seconds=delay))
                    total=len(inv)
                    row.update({kind+"_events":total,kind+"_covered":len(covered),
                        kind+"_detected":len(delays),kind+"_recall":len(delays)/total,
                        kind+"_median_delay_seconds":float(np.median(delays)) if delays else np.nan,
                        kind+"_pre_alert_events":len(pre_events)})
                rows.append(row)
                print(model,policy,target,"FPR",round(row["normal_fpr"]*100,3),
                      "operational",row["operational_detected"],"/",row["operational_events"],
                      "replay",row["replay_detected"],"/",row["replay_events"],
                      "updated traces",updated_traces,flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"causal_policy_comparison.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"causal_event_details.csv",index=False)
    # Fixed operating point is determined by calibration, not re-fit to eval labels.
    old=pd.read_csv(R/"phase13c2/threshold_sensitivity.csv")
    old=old[(old.stride==1)&(old.policy=="fixed")]
    new=result[result.policy=="fixed"]
    m=new.merge(old,on=["model","stride","policy","target_fpr"],suffixes=("_new","_old"),validate="one_to_one")
    require(len(m)==len(new),"Fixed reference configuration missing")
    diffs=[]
    for c in ["normal_fpr","operational_recall","manipulation_recall","replay_recall"]:
        diffs.append(float(np.max(np.abs(m[c+"_new"]-m[c+"_old"]))))
    require(max(diffs)<1e-10,"Fixed reference does not reproduce archived results")
    return len(result),len(m)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    print("PHASE 15A: cached validation only; no training; no test",flush=True)
    s,ev,d,cal,val,inventory=read_inputs()
    diag=diagnostic(cal,val,inventory,d)
    raw=raw_coverage(diag)
    (OUT/"raw_coverage_diagnosis.json").write_text(json.dumps(raw,indent=2),encoding="utf-8")
    print("RAW COVERAGE:",json.dumps(raw,indent=2),flush=True)
    attack_check=attack_onset_check(inventory)
    n,m=evaluate(cal,val,inventory)
    summary=dict(status="PHASE15A_DIAGNOSTIC_PILOT_COMPLETED",cached_rows=len(s),
      calibration_normal_windows=len(cal),evaluation_windows=len(val),
      operational_events=int((inventory.kind=="operational").sum()),
      pilot_configs=n,fixed_reference_configs_reproduced=m,attack_onset_screen=attack_check,
      source_hashes={str(p.relative_to(ROOT)):digest(p) for p in
         [SRC/"rolling_scores.csv",SRC/"event_inventory.csv",
          R/"phase13c2/event_details.csv",R/"phase13c2/threshold_sensitivity.csv"]},
      limitations=["Initial calibration assumes historical normal candidates, not proven clean.",
       "Cached separate traces are curated; not a continuous mixed live stream. State is reset per trace and gap.",
       "Adaptive thresholds use only earlier non-alert scores, not oracle normal labels, but screening can bias adaptation.",
       "Earlier threshold policies used ground-truth normal flags and retrospective block boundaries.",
       "Six operational evaluation events; small sample size and exploratory tuning.",
       "Attack onset is inherited from Phase 13C and must be verified from generation rules before final claims.",
       "No final parameter selection, test access, benchmark superiority or deployment claim."])
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nPhase 15A completed. Fixed reference rows reproduced:",m)
    print("Results:",OUT)

if __name__=="__main__":
    main()
