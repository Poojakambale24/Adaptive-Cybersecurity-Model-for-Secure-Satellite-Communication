"""Phase 15B: selected-channel coverage correction and scoring-bank evaluation.

Validation only. Frozen existing checkpoint weights. No training or test access.
Uses the reviewed Phase 13C raw-grid and attack protocol, changing only the
operational overlap scope and computing additional scores in one inference pass.
Separate curated scenario traces, not a continuous live stream.
"""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from zipfile import ZipFile
import ast, hashlib, json, math, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
OUT=R/"phase15b"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH=128
STEP=90_000_000_000
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
SCORE_COLS=["DTAAD","PatchAD","DTAAD_forecast_max","DTAAD_masked_max","DTAAD_max_fusion",
            "PatchAD_recent_fusion","PatchAD_max_fusion","PatchAD_reconstruction_max","stat_shift","stat_level"]
TARGETS=(.01,.03,.05,.10,.15,.20)
SOURCE_HASHES={'11A2_dtaad_model.py': '6f1fd0c624831bb465a42bf1144bc8ea2a7126a85672a187a0d0954a7f355fcf', '11A6_dtaad_advanced_optimization.py': 'b503eca667ca8ec02fb6c0da67562a013452fab1624362de5d15e7bcc2071c5b', '11B2_patchad_model.py': '5f9669775c2737c038786737eabaf21648b7052a409ca5ccbbb1b9200c4980bc', '11B3_patchad_training_optimization.py': 'c1ef696c6bf229c557c57afd0028e7d8ca0c5e6232fa43589dd08052e9e01a31', '13C_rolling_latency.py': '5fc771b7c80cadbcb65c185255b78dbddee9ee934bb7da8ea8f2463ee8bc2cd7'}
T=time.perf_counter()

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def hash_file(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def definitions(file,names,env=None):
    tree=ast.parse((ROOT/file).read_text(encoding="utf-8-sig"))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    require({n.name for n in nodes}==set(names),f"Missing definitions: {file}")
    require(all(not n.decorator_list for n in nodes),"Unexpected decorator")
    namespace=dict(torch=torch,nn=nn,F=F,np=np,math=math,DEVICE=DEVICE,BATCH=BATCH)
    namespace.update(env or {})
    exec(compile(ast.Module(body=nodes,type_ignores=[]),file,"exec"),namespace)
    return namespace

def stat_features(x):
    x=x.astype(np.float64)
    # Time-local level change, trend and high-frequency change.
    # All readings are observed by the window endpoint.
    diff=np.diff(x,axis=1)
    shift=np.concatenate([np.abs(x[:,-5:].mean(axis=1)-x[:,:15].mean(axis=1)),
                          np.abs(x[:,10:].mean(axis=1)-x[:,:10].mean(axis=1)),
                          np.abs(diff[:,-5:]).mean(axis=1)],axis=1)
    level=np.concatenate([x.mean(axis=1),x.std(axis=1),x.min(axis=1),x.max(axis=1),
                          np.abs(diff).mean(axis=1)],axis=1)
    return shift,level

def center_scale(x):
    center=np.median(x,axis=0)
    scale=np.maximum(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0),1e-4)
    return center,scale

def empirical_rank(ref,values):
    ref=np.sort(np.asarray(ref,dtype=float))
    return (np.searchsorted(ref,values,side="right")+.5)/(len(ref)+1)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    for name,h in SOURCE_HASHES.items():
        require(hashlib.sha256((ROOT/name).read_text(encoding="utf-8-sig").encode()).hexdigest()==h,
                f"Reviewed source changed: {name}")
    cfg=json.loads((R/'phase9a1/config.json').read_text())
    require(cfg["grid_seconds"]==90 and cfg["sequence_length"]==20,"Dataset configuration changed")
    channels=cfg['channels']; mean=np.array(cfg['scaler_mean']); scale=np.array(cfg['scaler_scale'])
    require(len(channels)==3 and (scale>0).all(),"Invalid scaler")
    print("PHASE 15B |",DEVICE,"| frozen models; no training; validation only",flush=True)
    a=definitions("11A2_dtaad_model.py",["CausalConv1d","TemporalBlock","TemporalAttentionBranch"])
    p=definitions("11B2_patchad_model.py",["TemporalPositionEncoding","AxisMixer","DualViewMixer",
        "PatchScaleEncoder","SatellitePatchAD","symmetric_kl","anomaly_components"])
    d=definitions("11A6_dtaad_advanced_optimization.py",["AdvancedSatelliteDTAAD","extract_errors"],
        dict(Branch=a["TemporalAttentionBranch"]))
    b=definitions("11B3_patchad_training_optimization.py",["extract_scores"],dict(arch=SimpleNamespace(**p)))
    df=R/"phase11a/advanced_optimization/V4_H5_MSE"; pf=R/"phase11b/training_optimization/P5_DENOISING"
    dm=d["AdvancedSatelliteDTAAD"](hidden=32,horizon=5).to(DEVICE)
    pm=p["SatellitePatchAD"](steps=20,channels=3,patch_sizes=(2,4,5),hidden=32,depth=2,dropout=.05).to(DEVICE)
    for m,f in [(dm,df),(pm,pf)]:
        m.load_state_dict(torch.load(f/"model.pt",map_location="cpu",weights_only=True),strict=True)
        m.eval()
    with np.load(df/"training_score_reference.npz",allow_pickle=False) as z:
        q=z["error_q95"]
        require(z["error_names"].tolist()==["forecast_mean","forecast_max","reconstruction_mean","reconstruction_max",
                "masked_reconstruction_mean","masked_reconstruction_max","combined_mean","combined_max","channel_max"],
                "DTAAD score order mismatch")
    pq=json.loads((pf/"score_reference.json").read_text())
    # The statistical extension is normalized from training normal candidates only.
    with np.load(R/"phase9a1/train_normal.npz",allow_pickle=False) as z:
        train=z["X"]
    require(train.shape==(18947,20,3) and np.isfinite(train).all(),"Training normal shape/data mismatch")
    sf,lf=stat_features(train)
    sc,ss=center_scale(sf); lc,ls=center_scale(lf)
    np.savez(OUT/"statistical_reference.npz",shift_center=sc,shift_scale=ss,level_center=lc,level_scale=ls)
    del train,sf,lf
    def score(X):
        e=d["extract_errors"](dm,X,5); v=b["extract_scores"](pm,X)
        dn=np.log1p(np.maximum(e,0)/np.maximum(q,1e-8))
        pn={k:np.log1p(np.maximum(v[k],0)/max(pq[k],1e-8)) for k in v}
        ds=(dn[:,0]+dn[:,4])/2
        ps=(pn["discrepancy_mean"]+pn["reconstruction_mean"]+pn["projection_mean"])/3
        sf,lf=stat_features(X)
        shift=np.max(np.maximum((sf-sc)/ss,0),axis=1)
        level=np.mean(np.abs((lf-lc)/ls),axis=1)
        result=np.column_stack([ds,ps,dn[:,1],dn[:,5],(dn[:,1]+dn[:,5])/2,
            (pn["recent_discrepancy"]+pn["recent_reconstruction"])/2,
            (pn["discrepancy_max"]+pn["reconstruction_max"]+pn["projection_max"])/3,
            pn["reconstruction_max"],shift,level])
        require(np.isfinite(result).all(),"Nonfinite score")
        return result
    with np.load(R/'phase9a1/validation_normal.npz') as z: X=z['X']; starts=z['start_ns']; ends=z['end_ns']
    order=np.argsort(starts); X=X[order]; starts=starts[order]; ends=ends[order]
    cut=np.sort(ends)[len(ends)*4//10-1]
    # Normal runs: only concatenate exactly adjacent, audited windows.
    parts=np.split(np.arange(len(X)),np.flatnonzero(starts[1:]!=ends[:-1]+STEP)+1)
    rows=[]
    def emit(values,times,kind,event,onset,partition):
        if len(values)<20:return
        w=np.lib.stride_tricks.sliding_window_view(values,20,axis=0).transpose(0,2,1)
        valid=np.isfinite(w).all(axis=(1,2)); idx=np.flatnonzero(valid)
        if not len(idx):return
        for j in range(0,len(idx),4096):
            ii=idx[j:j+4096]; s=score(np.ascontiguousarray(w[ii],dtype=np.float32))
            for k,sv in zip(ii,s):
                rows.append((kind,event,partition,int(times[k]),int(times[k+19]),int(k),int(onset),*map(float,sv)))
    print('Scoring contiguous normal-candidate runs',flush=True)
    for i,part in enumerate(parts):
        # Split before rolling, no shared readings across calibration/evaluation.
        for partition,ids in [('calibration',part[ends[part]<=cut]),('evaluation',part[starts[part]>cut])]:
            if len(ids):
                v=X[ids].reshape(-1,3); ts=starts[ids[0]]+np.arange(len(v),dtype=np.int64)*STEP
                emit(v,ts,'normal',str(i),0,partition)
    # Raw event context, same causal forward-fill and original scaler.
    DATA=ROOT/'ESA-Mission1'; labels=pd.read_csv(DATA/'labels.csv'); types=pd.read_csv(DATA/'anomaly_types.csv')
    for c in ['StartTime','EndTime']: labels[c]=pd.to_datetime(labels[c],utc=True)
    labels=labels.merge(types[['ID','Category']],on='ID',how='left',validate='many_to_one')
    selected=labels[(labels.Category.str.strip()=='Anomaly') & labels.Channel.isin(channels)]
    series={}
    for ch in channels:
        print('Loading',ch,flush=True)
        with ZipFile(DATA/'channels'/f'{ch}.zip') as z:
            with z.open(ch) as f: raw=pd.read_pickle(f)
        s=pd.Series(pd.to_numeric(raw[ch],errors='coerce').to_numpy(dtype=np.float32),index=pd.to_datetime(raw.index,utc=True)).sort_index()
        series[ch]=s.groupby(level=0).last() if s.index.has_duplicates else s
        del raw
    lo,hi=map(pd.Timestamp,cfg['split_boundaries']['validation'])
    def raw_grid(grid):
        cols=[]
        for ch in channels:
            local=series[ch].loc[grid[0]-pd.Timedelta(seconds=180):grid[-1]]
            cols.append(local.reindex(grid,method='ffill',tolerance=pd.Timedelta(seconds=180)).to_numpy())
        return ((np.column_stack(cols).astype(np.float64)-mean)/scale).astype(np.float32)
    # Include every selected-channel validation event, not just retained positive windows.
    events=[]
    print('Scoring operational events with selected-channel overlap masking',flush=True)
    for eid,g in selected.groupby('ID'):
        onset=g.StartTime.min(); end=g.EndTime.max(); begin=onset-pd.Timedelta(seconds=1800)
        if begin<lo or end>hi:continue
        partition='calibration' if end.value<=cut else 'evaluation' if begin.value>cut else None
        if partition is None:continue
        grid=pd.date_range(begin,end,freq='90s'); ts=grid.as_unit('ns').asi8
        v=raw_grid(grid)
        # Exclude overlapping annotations on observed channels only.
        # Keep the original conservative masking of any selected-channel conflict.
        other=labels[(labels.ID!=eid)&labels.Channel.isin(channels)&(labels.StartTime<=end)&(labels.EndTime>=begin)]
        for r in other.itertuples():v[(grid>=r.StartTime)&(grid<=r.EndTime)]=np.nan
        events.append(('operational',str(eid),partition,onset.value))
        before=len(rows)
        emit(v,ts,'operational',str(eid),onset.value,partition)
        print(str(eid),partition,'windows',len(rows)-before,flush=True)
    # Controlled attacks: preserve saved attacked readings, prepend authentic history.
    with np.load(R/'phase9b/validation_attacks.npz') as z:
        ax=z['X']; ay=z['y']; asts=z['target_start_ns']; aends=z['target_end_ns']
    print('Scoring controlled attack scenarios',flush=True)
    for i in np.flatnonzero(np.isin(ay,[2,3])):
        st=int(asts[i]); en=int(aends[i]); begin=st-19*STEP
        partition='calibration' if en<=cut else 'evaluation' if begin>cut else None
        if partition is None or begin<lo.value:continue
        grid=pd.to_datetime(begin+np.arange(39,dtype=np.int64)*STEP,utc=True)
        # Avoid introducing unrelated official events into attack prehistory.
        if ((labels.StartTime<=grid[-1])&(labels.EndTime>=grid[0])).any():continue
        v=raw_grid(grid); v[-20:]=ax[i]
        kind='manipulation' if ay[i]==2 else 'replay'; onset=st+12*STEP
        events.append((kind,str(i),partition,onset)); emit(v,grid.as_unit('ns').asi8,kind,str(i),onset,partition)
    print('Scoring complete',len(rows),flush=True)
    scores=pd.DataFrame(rows,columns=META+SCORE_COLS)
    scores.to_csv(OUT/'rolling_score_bank.csv',index=False)
    ev=pd.DataFrame(events,columns=['kind','event','partition','onset_ns']); ev.to_csv(OUT/'event_inventory.csv',index=False)
    # All common Phase 13C windows must reproduce the frozen original scores.
    old=pd.read_csv(R/"phase13c/rolling_scores.csv",dtype={"event":str})
    key=["kind","event","partition","offset"]
    require(not scores.duplicated(key).any() and not old.duplicated(key).any(),"Duplicate cache keys")
    match=old.merge(scores,on=key,how="left",suffixes=("_old","_new"),validate="one_to_one",indicator=True)
    require(match._merge.eq("both").all(),"Old window disappeared after coverage correction")
    for c in ["start_ns","end_ns","onset_ns"]:
        require(np.array_equal(match[c+"_old"].to_numpy(),match[c+"_new"].to_numpy()),f"Timestamp changed: {c}")
    for c in ["DTAAD","PatchAD"]:
        require(np.allclose(match[c+"_old"],match[c+"_new"],rtol=1e-4,atol=1e-6),f"{c} old baseline score mismatch")
    new_only=scores.merge(old[key],on=key,how="left",indicator=True)
    new_only=new_only[new_only._merge=="left_only"]
    require(new_only.kind.eq("operational").all(),"Unexpected change in normal/attack coverage")
    inventory=ev[ev.partition=="evaluation"].copy()
    require(not inventory.duplicated(["kind","event"]).any(),"Duplicate events")
    old_ev=pd.read_csv(R/"phase13c/event_inventory.csv",dtype={"event":str})
    require(ev.sort_values(["kind","event","partition"]).reset_index(drop=True).equals(
            old_ev.sort_values(["kind","event","partition"]).reset_index(drop=True)),"Event inventory changed")
    coverage=[]
    for e in inventory[inventory.kind=="operational"].itertuples():
        earlier=old[(old.kind=="operational")&(old.event==e.event)&(old.partition=="evaluation")&
                    (old.end_ns>=e.onset_ns)]
        now=scores[(scores.kind=="operational")&(scores.event==e.event)&(scores.partition=="evaluation")&
                    (scores.end_ns>=e.onset_ns)]
        coverage.append(dict(event=e.event,old_post_windows=len(earlier),corrected_post_windows=len(now)))
    cov=pd.DataFrame(coverage)
    cov.to_csv(OUT/"coverage_comparison.csv",index=False)
    print("COVERAGE CORRECTION",flush=True); print(cov.to_string(index=False),flush=True)
    print("Original common windows reproduced:",len(match),"| added operational windows:",len(new_only),flush=True)
    evaluate(scores,inventory)
    summary=dict(status="PHASE15B_EXPLORATORY_COMPLETED",device=str(DEVICE),old_common_windows=len(match),
        added_operational_windows=len(new_only),operational_events=len(cov),
        operational_covered=int((cov.corrected_post_windows>0).sum()),
        runtime_seconds=time.perf_counter()-T,
        checkpoint_hashes={str(p.relative_to(ROOT)):hash_file(p) for p in [df/"model.pt",pf/"model.pt"]},
        limitations=["Validation-only exploratory scoring bank. No final configuration chosen.",
          "Labels used for offline calibration and event coverage, never for a current score or fixed threshold.",
          "Event traces are separately curated and aligned; not a continuous mixed operational stream.",
          "Other selected-channel overlapping annotations remain conservatively masked.",
          "Recovered event windows change the evaluation protocol; compare all models on corrected coverage.",
          "No benchmark superiority or independent test claim."])
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nPHASE 15B COMPLETED",flush=True)
    print("Results:",OUT,flush=True)

def evaluate(scores,inventory):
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
    res.to_csv(OUT/"score_policy_comparison.csv",index=False)
    pd.DataFrame(event_rows).to_csv(OUT/"score_event_details.csv",index=False)
    # A diagnostic shortlist, never a final independent-test selection.
    eligible=res[(res.normal_fpr<=.05)&(res.manipulation_recall>=.95)].copy()
    eligible=eligible.sort_values(["operational_detected","replay_recall","normal_fpr","operational_median_delay_seconds"],
                                   ascending=[False,False,True,True])
    eligible.to_csv(OUT/"exploratory_shortlist.csv",index=False)
    cols=["family","score","target_fpr","normal_fpr","operational_detected","operational_events",
         "operational_median_delay_seconds","manipulation_recall","replay_recall","replay_pre_alert_events"]
    print("\nSCORE CANDIDATES:",len(res),"| exploratory eligible:",len(eligible),flush=True)
    print(eligible[cols].groupby("family",sort=False).head(5).to_string(index=False),flush=True)

if __name__=="__main__":
    main()
