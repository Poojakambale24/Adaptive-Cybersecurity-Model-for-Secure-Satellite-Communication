"""Validation-only rolling-window pilot. No training or test access."""
from pathlib import Path
import ast, importlib, json, time
from zipfile import ZipFile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'; OUT=R/'phase13c'; OUT.mkdir(parents=True,exist_ok=True)
DEVICE=torch.device('cuda'); BATCH=128
T=time.perf_counter(); STEP=90_000_000_000; STRIDES=(20,10,5,1)
cfg=json.loads((R/'phase9a1/config.json').read_text())
assert cfg['grid_seconds']==90 and cfg['sequence_length']==20
channels=cfg['channels']; mean=np.array(cfg['scaler_mean']); scale=np.array(cfg['scaler_scale'])
# Extract only definitions, never execute training script top-level code.
def definitions(file,names,env):
    tree=ast.parse((ROOT/file).read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),file,'exec'),env)
    return env
base=dict(torch=torch,nn=nn,F=F,np=np,DEVICE=DEVICE,BATCH=BATCH)
a=importlib.import_module('11A2_dtaad_model'); p=importlib.import_module('11B2_patchad_model')
d=definitions('11A6_dtaad_advanced_optimization.py',['AdvancedSatelliteDTAAD','extract_errors'],dict(base,Branch=a.TemporalAttentionBranch))
b=definitions('11B3_patchad_training_optimization.py',['extract_scores'],dict(base,arch=p))
df=R/'phase11a/advanced_optimization/V4_H5_MSE'; pf=R/'phase11b/training_optimization/P5_DENOISING'
dm=d['AdvancedSatelliteDTAAD'](hidden=32,horizon=5).to(DEVICE)
pm=p.SatellitePatchAD(steps=20,channels=3,patch_sizes=(2,4,5),hidden=32,depth=2,dropout=.05).to(DEVICE)
for m,f in [(dm,df),(pm,pf)]:
    m.load_state_dict(torch.load(f/'model.pt',map_location=DEVICE,weights_only=True)); m.eval()
with np.load(df/'training_score_reference.npz') as z: q=z['error_q95']
pq=json.loads((pf/'score_reference.json').read_text())
def score(X):
    e=d['extract_errors'](dm,X,5); v=b['extract_scores'](pm,X)
    ds=(np.log1p(e[:,0]/max(q[0],1e-8))+np.log1p(e[:,4]/max(q[4],1e-8)))/2
    ps=sum(np.log1p(v[k]/max(pq[k],1e-8)) for k in ['discrepancy_mean','reconstruction_mean','projection_mean'])/3
    return np.column_stack([ds,ps])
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
        for k,(ds,ps) in zip(ii,s):
            rows.append((kind,event,partition,int(times[k]),int(times[k+19]),int(k),int(onset),float(ds),float(ps)))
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
for eid,g in selected.groupby('ID'):
    onset=g.StartTime.min(); end=g.EndTime.max(); begin=onset-pd.Timedelta(seconds=1800)
    if begin<lo or end>hi:continue
    partition='calibration' if end.value<=cut else 'evaluation' if begin.value>cut else None
    if partition is None:continue
    grid=pd.date_range(begin,end,freq='90s'); ts=grid.as_unit('ns').asi8
    v=raw_grid(grid)
    # Exclude ambiguous windows touching another official event.
    other=labels[(labels.ID!=eid)&(labels.StartTime<=end)&(labels.EndTime>=begin)]
    for r in other.itertuples():v[(grid>=r.StartTime)&(grid<=r.EndTime)]=np.nan
    events.append(('operational',str(eid),partition,onset.value))
    emit(v,ts,'operational',str(eid),onset.value,partition)
# Controlled attacks: preserve saved attacked readings, prepend authentic history.
with np.load(R/'phase9b/validation_attacks.npz') as z:
    ax=z['X']; ay=z['y']; asts=z['target_start_ns']; aends=z['target_end_ns']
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
scores=pd.DataFrame(rows,columns=['kind','event','partition','start_ns','end_ns','offset','onset_ns','DTAAD','PatchAD'])
scores.to_csv(OUT/'rolling_scores.csv',index=False)
ev=pd.DataFrame(events,columns=['kind','event','partition','onset_ns']); ev.to_csv(OUT/'event_inventory.csv',index=False)
# Normal-only calibration: common 5% target window FPR, fixed or cumulative past-normal recalibration.
# This is a new protocol, not the earlier recall-constrained threshold policy.
results=[]; details=[]
for stride in STRIDES:
    s=scores[(scores.offset+1)%stride==0].copy()
    # Anchor stride-20 at the original full window endpoint (offset zero).
    s=scores[scores.offset%stride==0].copy()
    cal=s[(s.partition=='calibration')&(s.kind=='normal')]; val=s[s.partition=='evaluation'].copy()
    assert len(cal)>100 and len(val)>0
    for model in ['DTAAD','PatchAD']:
        fixed=float(np.quantile(cal[model],.95,method='higher'))
        boundaries=np.array_split(np.sort(val.loc[val.kind=='normal','end_ns'].to_numpy()),6)
        edges=np.array([x[-1] for x in boundaries[:-1]])
        val['block']=np.searchsorted(edges,val.end_ns,side='left')
        for policy in ['fixed','cumulative']:
            pred=[]
            for block,g in val.groupby('block'):
                history=val[(val.kind=='normal')&(val.block<block)&(val.end_ns<g.start_ns.min())]
                threshold=fixed if policy=='fixed' or history.empty else float(np.quantile(np.r_[cal[model],history[model]],.95,method='higher'))
                h=g.copy(); h['alert']=h[model]>threshold; h['threshold']=threshold; pred.append(h)
            pred=pd.concat(pred); normal=pred[pred.kind=='normal']; fpr=normal.alert.mean()
            for kind in ['operational','manipulation','replay']:
                inventory=ev[(ev.partition=='evaluation')&(ev.kind==kind)]
                delays=[]; pre=0
                for e in inventory.itertuples():
                    g=pred[(pred.kind==kind)&(pred.event==e.event)]
                    pre+=int(g.loc[g.end_ns<e.onset_ns,'alert'].any())
                    hit=g[(g.end_ns>=e.onset_ns)&g.alert]
                    delay=float((hit.end_ns.min()-e.onset_ns)/1e9) if len(hit) else np.nan
                    delays.append(delay); details.append(dict(model=model,stride=stride,policy=policy,kind=kind,event=e.event,delay_seconds=delay))
                n=len(delays); hits=np.isfinite(delays).sum()
                results.append(dict(model=model,stride=stride,policy=policy,kind=kind,normal_fpr=fpr,normal_windows=len(normal),events=n,detected=int(hits),event_recall=hits/n if n else np.nan,median_delay_seconds=float(np.nanmedian(delays)) if hits else np.nan,pre_onset_alert_events=pre))
res=pd.DataFrame(results); res.to_csv(OUT/'stride_comparison.csv',index=False)
pd.DataFrame(details).to_csv(OUT/'event_delays.csv',index=False)
for metric in ['normal_fpr','event_recall','median_delay_seconds','pre_onset_alert_events']:
    for kind in (['operational'] if metric=='normal_fpr' else ['operational','manipulation','replay']):
        fig,ax=plt.subplots(figsize=(8,5))
        for (m,p),g in res[res.kind==kind].groupby(['model','policy']):
            g=g.sort_values('stride'); ax.plot(g.stride,g[metric],marker='o',label=f'{m} {p}')
        ax.set_xticks(STRIDES); ax.set_xlabel('Stride (readings)'); ax.set_ylabel(metric.replace('_',' ')); ax.set_title(f'{kind}: {metric.replace("_"," ")}'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
        for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{kind}_{metric}.{ext}',dpi=250)
        plt.close(fig)
print(res.to_string(index=False)); print('Runtime seconds:',time.perf_counter()-T)
print('PHASE_13C_ROLLING_PILOT_COMPLETED; validation only; no retraining')
