from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T=time.perf_counter()
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'results/phase13c'
if not SRC.exists(): SRC=ROOT
OUT=ROOT/'results/phase13c2'; OUT.mkdir(parents=True,exist_ok=True)
scores=pd.read_csv(SRC/'rolling_scores.csv',dtype={'event':str})
ev=pd.read_csv(SRC/'event_inventory.csv',dtype={'event':str})
assert not scores[['DTAAD','PatchAD']].isna().any().any()
rows=[]; details=[]
for stride in [1,5]:
    s=scores[scores.offset%stride==0].copy()
    cal=s[(s.partition=='calibration')&(s.kind=='normal')]
    val=s[s.partition=='evaluation'].copy()
    edges=np.array([x[-1] for x in np.array_split(np.sort(val.loc[val.kind=='normal','end_ns'].to_numpy()),6)[:-1]])
    val['block']=np.searchsorted(edges,val.end_ns,side='left')
    for model in ['DTAAD','PatchAD']:
        for target in [.01,.02,.03,.05,.10,.15,.20]:
            fixed=float(np.quantile(cal[model],1-target,method='higher'))
            for policy in ['fixed','cumulative','rolling_2','rolling_3']:
                parts=[]
                for block,g in val.groupby('block'):
                    hist=val[(val.kind=='normal')&(val.block<block)&(val.end_ns<g.start_ns.min())]
                    if policy.startswith('rolling_'):
                        hist=hist[hist.block>=block-int(policy[-1])]
                    ref=cal[model].to_numpy() if policy=='fixed' or len(hist)<100 else (np.r_[cal[model],hist[model]] if policy=='cumulative' else hist[model].to_numpy())
                    h=g.copy(); h['alert']=h[model]>np.quantile(ref,1-target,method='higher'); parts.append(h)
                pred=pd.concat(parts); normal=pred[pred.kind=='normal']
                r=dict(model=model,stride=stride,policy=policy,target_fpr=target,normal_fpr=normal.alert.mean(),normal_windows=len(normal))
                for kind in ['operational','manipulation','replay']:
                    inventory=ev[(ev.partition=='evaluation')&(ev.kind==kind)]
                    g=pred[pred.kind==kind]; eligible=g[g.end_ns>=g.onset_ns]
                    first=eligible[eligible.alert].groupby('event').end_ns.min()
                    d=inventory.copy(); d['hit_ns']=d.event.map(first.astype('Int64')); d['delay_seconds']=(d.hit_ns-d.onset_ns)/1e9
                    covered=d.event.isin(eligible.event); hit=d.delay_seconds.notna(); pre=g[(g.end_ns<g.onset_ns)&g.alert].event.nunique()
                    r.update({kind+'_events':len(d),kind+'_covered':int(covered.sum()),kind+'_detected':int(hit.sum()),kind+'_recall':hit.mean(),kind+'_covered_recall':hit.sum()/covered.sum() if covered.any() else np.nan,kind+'_median_delay':float(d.delay_seconds.dropna().median()) if hit.any() else np.nan,kind+'_pre_alert_events':pre})
                    for e,c in zip(d.itertuples(),covered):
                        details.append(dict(model=model,stride=stride,policy=policy,target_fpr=target,kind=kind,event=e.event,covered=bool(c),delay_seconds=e.delay_seconds))
                rows.append(r)
res=pd.DataFrame(rows); res.to_csv(OUT/'threshold_sensitivity.csv',index=False)
pd.DataFrame(details).to_csv(OUT/'event_details.csv',index=False)
# Exploratory ranking only; do not select on independent test data.
short=res[(res.normal_fpr<=.05)&(res.manipulation_recall>=.95)].copy()
short=short.sort_values(['operational_recall','replay_recall','manipulation_median_delay','normal_fpr'],ascending=[False,False,True,True])
short.to_csv(OUT/'exploratory_shortlist.csv',index=False)
for kind in ['operational','replay','manipulation']:
    fig,ax=plt.subplots(figsize=(8,5))
    for (model,stride),g in res.groupby(['model','stride']):
        ax.scatter(g.normal_fpr*100,g[kind+'_recall']*100,label=f'{model}, stride {stride}',alpha=.65)
    ax.set(xlabel='Normal-candidate FPR (%)',ylabel='Event recall (%)',title=f'{kind.title()}: threshold sensitivity (validation)'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    for ext in ['png','svg','pdf']: fig.savefig(OUT/f'{kind}_tradeoff.{ext}',dpi=200)
    plt.close(fig)
cols=['model','stride','policy','target_fpr','normal_fpr','operational_recall','replay_recall','manipulation_recall','manipulation_median_delay']
print('Configurations:',len(res)); print('Exploratory shortlist (FPR <= 5%, manipulation recall >= 95%):'); print(short[cols].head(12).to_string(index=False)); print('Runtime seconds:',round(time.perf_counter()-T,2)); print('PHASE_13C2_COMPLETED; exploratory validation only')
