"""Resume Phase 15B from its existing validation score cache.

Targeted GPU inference for changed operational batches only. No training, test access, or edits to existing results.
This script verifies old/common windows and event identities before using the
same Phase 15B fixed-policy evaluation. Original tolerances retained.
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
    mismatch = match.loc[discrepant, KEY+["DTAAD_old","DTAAD_new","PatchAD_old","PatchAD_new"]].copy()
    mismatch.to_csv(OUT/"common_score_discrepancies.csv",index=False)
    if len(mismatch):
        print("[REVIEW] Common scores outside original tolerance:",len(mismatch),flush=True)
        print(mismatch.groupby(["kind","event","partition"]).size().to_string(),flush=True)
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
    replay = replay_affected_events(cache, old, scores, mismatch, new_only, ev)
    return scores, inventory, cov, {
        "old_common_windows": len(match),
        "added_operational_windows": len(new_only),
        "operational_events": len(cov),
        "operational_covered": int(cov.corrected_post_windows.gt(0).sum()),
        "calibration_normal_windows": len(cal),
        "evaluation_normal_windows": int(val.kind.eq("normal").sum()),
        "score_reproduction": diagnostics,
        "targeted_replay": replay,
        "input_sha256": fingerprints,
    }


def batch_groups(offsets, wanted):
    """Original emit chunks were 4096 = 32 batches of 128."""
    offsets = np.asarray(offsets, dtype=np.int64)
    wanted = np.asarray(wanted, dtype=np.int64)
    if not len(wanted):
        return []
    loc = np.searchsorted(offsets, wanted)
    require((loc < len(offsets)).all() and np.array_equal(offsets[loc], wanted),
            "Requested offset is absent from its original batch")
    return [slice(int(i)*128, min(int(i)*128+128, len(offsets)))
            for i in np.unique(loc // 128)]


def replay_affected_events(cache, old, scores, mismatch, new_only, inventory):
    import ast
    import math
    from types import SimpleNamespace
    from zipfile import ZipFile
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    source_hashes = {'11A2_dtaad_model.py': '6f1fd0c624831bb465a42bf1144bc8ea2a7126a85672a187a0d0954a7f355fcf',
        '11A6_dtaad_advanced_optimization.py': 'b503eca667ca8ec02fb6c0da67562a013452fab1624362de5d15e7bcc2071c5b',
        '11B2_patchad_model.py': '5f9669775c2737c038786737eabaf21648b7052a409ca5ccbbb1b9200c4980bc',
        '11B3_patchad_training_optimization.py': 'c1ef696c6bf229c557c57afd0028e7d8ca0c5e6232fa43589dd08052e9e01a31',
        '13C_rolling_latency.py': '5fc771b7c80cadbcb65c185255b78dbddee9ee934bb7da8ea8f2463ee8bc2cd7'}
    for file, expected in source_hashes.items():
        require(hashlib.sha256((ROOT/file).read_text(encoding="utf-8-sig").encode()).hexdigest()==expected,
                f"Reviewed source changed: {file}")
    require(torch.cuda.is_available(), "CUDA required for matching the original GPU batches")
    device=torch.device("cuda")
    require(mismatch.kind.eq("operational").all(), "Non-operational score mismatches; targeted operational replay cannot explain them")
    trace_keys = ["kind","event","partition"]
    affected=pd.concat([mismatch[trace_keys], new_only[trace_keys]],ignore_index=True).drop_duplicates()
    require(affected.kind.eq("operational").all(), "Unexpected affected scenario")
    print("Targeted raw replay:", affected[["event","partition"]].to_string(index=False),flush=True)

    def definitions(file,names,env=None):
        tree=ast.parse((ROOT/file).read_text(encoding="utf-8-sig"))
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        require({n.name for n in nodes}==set(names), f"Missing definitions: {file}")
        require(all(not n.decorator_list for n in nodes), "Unexpected source decorator")
        scope=dict(torch=torch,nn=nn,F=F,np=np,math=math,DEVICE=device,BATCH=128)
        scope.update(env or {})
        exec(compile(ast.Module(body=nodes,type_ignores=[]),file,"exec"),scope)
        return scope

    a=definitions("11A2_dtaad_model.py",["CausalConv1d","TemporalBlock","TemporalAttentionBranch"])
    p=definitions("11B2_patchad_model.py",["TemporalPositionEncoding","AxisMixer","DualViewMixer",
        "PatchScaleEncoder","SatellitePatchAD","symmetric_kl","anomaly_components"])
    d=definitions("11A6_dtaad_advanced_optimization.py",["AdvancedSatelliteDTAAD","extract_errors"],
        dict(Branch=a["TemporalAttentionBranch"]))
    b=definitions("11B3_patchad_training_optimization.py",["extract_scores"],dict(arch=SimpleNamespace(**p)))
    df=R/"phase11a/advanced_optimization/V4_H5_MSE"; pf=R/"phase11b/training_optimization/P5_DENOISING"
    dm=d["AdvancedSatelliteDTAAD"](hidden=32,horizon=5).to(device)
    pm=p["SatellitePatchAD"](steps=20,channels=3,patch_sizes=(2,4,5),hidden=32,depth=2,dropout=.05).to(device)
    for model, folder in [(dm,df),(pm,pf)]:
        model.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True),strict=True)
        model.eval()
    with np.load(df/"training_score_reference.npz",allow_pickle=False) as z:
        q=z["error_q95"]
        require(z["error_names"].tolist()==["forecast_mean","forecast_max","reconstruction_mean","reconstruction_max",
                "masked_reconstruction_mean","masked_reconstruction_max","combined_mean","combined_max","channel_max"],
                "DTAAD score order mismatch")
    pq=json.loads((pf/"score_reference.json").read_text())

    def stat_features(x):
        x=x.astype(np.float64)
        diff=np.diff(x,axis=1)
        shift=np.concatenate([np.abs(x[:,-5:].mean(axis=1)-x[:,:15].mean(axis=1)),
                              np.abs(x[:,10:].mean(axis=1)-x[:,:10].mean(axis=1)),
                              np.abs(diff[:,-5:]).mean(axis=1)],axis=1)
        level=np.concatenate([x.mean(axis=1),x.std(axis=1),x.min(axis=1),x.max(axis=1),
                              np.abs(diff).mean(axis=1)],axis=1)
        return shift,level

    def center_scale(x):
        return np.median(x,axis=0),np.maximum(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0),1e-4)

    with np.load(R/"phase9a1/train_normal.npz",allow_pickle=False) as z:
        train=z["X"]
    require(train.shape==(18947,20,3) and np.isfinite(train).all(),"Training reference shape mismatch")
    sf,lf=stat_features(train)
    sc,ss=center_scale(sf); lc,ls=center_scale(lf)
    del train,sf,lf
    with np.load(cache/"statistical_reference.npz",allow_pickle=False) as z:
        for name, ref in [("shift_center",sc),("shift_scale",ss),("level_center",lc),("level_scale",ls)]:
            require(np.allclose(z[name],ref,rtol=1e-10,atol=1e-12), f"Training-stat reference mismatch: {name}")
    print("[PASS] Training-only statistical reference reproduced",flush=True)

    def score(X, old_mode):
        X=np.ascontiguousarray(X,dtype=np.float32)
        e=d["extract_errors"](dm,X,5); v=b["extract_scores"](pm,X)
        if old_mode:
            ds=(np.log1p(e[:,0]/max(q[0],1e-8))+np.log1p(e[:,4]/max(q[4],1e-8)))/2
            ps=sum(np.log1p(v[k]/max(pq[k],1e-8)) for k in
                   ["discrepancy_mean","reconstruction_mean","projection_mean"])/3
            return np.column_stack([ds,ps])
        dn=np.log1p(np.maximum(e,0)/np.maximum(q,1e-8))
        pn={k:np.log1p(np.maximum(v[k],0)/max(pq[k],1e-8)) for k in v}
        ds=(dn[:,0]+dn[:,4])/2
        ps=(pn["discrepancy_mean"]+pn["reconstruction_mean"]+pn["projection_mean"])/3
        sf,lf=stat_features(X)
        shift=np.max(np.maximum((sf-sc)/ss,0),axis=1)
        level=np.mean(np.abs((lf-lc)/ls),axis=1)
        return np.column_stack([ds,ps,dn[:,1],dn[:,5],(dn[:,1]+dn[:,5])/2,
            (pn["recent_discrepancy"]+pn["recent_reconstruction"])/2,
            (pn["discrepancy_max"]+pn["reconstruction_max"]+pn["projection_max"])/3,
            pn["reconstruction_max"],shift,level])

    cfg=json.loads((R/"phase9a1/config.json").read_text())
    require(cfg["grid_seconds"]==90 and cfg["sequence_length"]==20,"Dataset configuration changed")
    channels=cfg["channels"]; mean=np.array(cfg["scaler_mean"]); scale=np.array(cfg["scaler_scale"])
    require(len(channels)==3 and (scale>0).all(),"Invalid scaler")
    data=ROOT/"ESA-Mission1"
    labels=pd.read_csv(data/"labels.csv"); types=pd.read_csv(data/"anomaly_types.csv")
    for col in ["StartTime","EndTime"]: labels[col]=pd.to_datetime(labels[col],utc=True)
    labels=labels.merge(types[["ID","Category"]],on="ID",how="left",validate="many_to_one")
    selected=labels[(labels.Category.str.strip()=="Anomaly") & labels.Channel.isin(channels)]
    lo,hi=map(pd.Timestamp,cfg["split_boundaries"]["validation"])
    with np.load(R/"phase9a1/validation_normal.npz",allow_pickle=False) as z:
        ends=z["end_ns"]
    cut=np.sort(ends)[len(ends)*4//10-1]
    del ends
    contexts={}
    for e in affected.itertuples(index=False):
        g=selected[selected.ID.astype(str).eq(e.event)]
        require(len(g)>0,f"Missing operational label {e.event}")
        onset=g.StartTime.min(); end=g.EndTime.max(); begin=onset-pd.Timedelta(seconds=1800)
        require(begin>=lo and end<=hi, f"{e.event}: not inside validation bounds")
        partition="calibration" if end.value<=cut else "evaluation" if begin.value>cut else None
        require(partition==e.partition,f"{e.event}: partition mismatch")
        inv=inventory[(inventory.kind=="operational")&(inventory.event==e.event)&(inventory.partition==e.partition)]
        require(len(inv)==1 and int(inv.onset_ns.iloc[0])==onset.value,"Raw event onset mismatch")
        grid=pd.date_range(begin,end,freq="90s")
        contexts[(e.event,e.partition)]=(onset,end,grid,[])
    # Keep only small aligned validation event grids in memory.
    for ch in channels:
        print("Reading raw validation context:",ch,flush=True)
        with ZipFile(data/"channels"/f"{ch}.zip") as z:
            with z.open(ch) as f: raw=pd.read_pickle(f)
        s=pd.Series(pd.to_numeric(raw[ch],errors="coerce").to_numpy(dtype=np.float32),
                    index=pd.to_datetime(raw.index,utc=True)).sort_index()
        del raw
        if s.index.has_duplicates: s=s.groupby(level=0).last()
        for _,(_,_,grid,cols) in contexts.items():
            local=s.loc[grid[0]-pd.Timedelta(seconds=180):grid[-1]]
            cols.append(local.reindex(grid,method="ffill",tolerance=pd.Timedelta(seconds=180)).to_numpy())
        del s

    reports=[]; context_changed=0; checked_mismatches=0; checked_new=0
    for (event,part),(onset,end,grid,cols) in contexts.items():
        raw=((np.column_stack(cols).astype(np.float64)-mean)/scale).astype(np.float32)
        times=grid.as_unit("ns").asi8
        other=labels[(labels.ID.astype(str)!=event)&(labels.StartTime<=end)&(labels.EndTime>=grid[0])]
        views=[]; indices=[]
        for corrected in [False,True]:
            v=raw.copy()
            mask_labels=other[other.Channel.isin(channels)] if corrected else other
            for r in mask_labels.itertuples():
                v[(grid>=r.StartTime)&(grid<=r.EndTime)]=np.nan
            w=np.lib.stride_tricks.sliding_window_view(v,20,axis=0).transpose(0,2,1)
            views.append(w)
            indices.append(np.flatnonzero(np.isfinite(w).all(axis=(1,2))))
        old_idx,new_idx=indices
        a=old[(old.kind=="operational")&(old.event==event)&(old.partition==part)].sort_values("offset")
        n=scores[(scores.kind=="operational")&(scores.event==event)&(scores.partition==part)].sort_values("offset")
        for bank,idx in [(a,old_idx),(n,new_idx)]:
            require(np.array_equal(bank.offset.to_numpy(),idx),f"{event}: reconstructed window offsets differ from cache")
            require(np.array_equal(bank.start_ns.to_numpy(),times[idx]) and
                    np.array_equal(bank.end_ns.to_numpy(),times[idx+19]),f"{event}: raw timestamps mismatch")
        require(np.array_equal(views[0][old_idx],views[1][old_idx]),
                f"{event}: common input values changed")
        extra=np.setdiff1d(new_idx,old_idx)
        wanted=mismatch[(mismatch.event==event)&(mismatch.partition==part)].offset.to_numpy(dtype=np.int64)
        expected_extra=new_only[(new_only.event==event)&(new_only.partition==part)].offset.to_numpy(dtype=np.int64)
        require(np.array_equal(extra,np.sort(expected_extra)),f"{event}: coverage addition mismatch")
        for k in wanted:
            ai=int(np.searchsorted(old_idx,k)); ni=int(np.searchsorted(new_idx,k))
            old_batch=old_idx[(ai//128)*128:(ai//128+1)*128]
            new_batch=new_idx[(ni//128)*128:(ni//128+1)*128]
            context_changed+=int(not np.array_equal(old_batch,new_batch))
        checked_mismatches+=len(wanted)
        checked_new+=len(extra)
        print(f"{event} {part}: old {len(old_idx):,}; corrected {len(new_idx):,}; "
              f"mismatched common {len(wanted)}; new {len(extra)}",flush=True)
        for old_mode,bank,idx,w,needed in [
            (True,a,old_idx,views[0],wanted),
            (False,n,new_idx,views[1],np.union1d(wanted,extra))]:
            modes="old" if old_mode else "corrected"
            batches=batch_groups(idx,needed)
            columns=["DTAAD","PatchAD"] if old_mode else SCORE_COLS
            maximum=0.; row_count=0
            for j,sl in enumerate(batches):
                positions=idx[sl]
                actual=score(w[positions],old_mode)
                expected=bank.iloc[sl][columns].to_numpy(dtype=float)
                close=np.isclose(expected,actual,rtol=1e-4,atol=1e-6)
                if not close.all():
                    rr,cc=np.argwhere(~close)[0]
                    raise ValueError(f"{event} {modes} targeted replay mismatch: offset {positions[rr]}, "
                                     f"score {columns[cc]}, saved {expected[rr,cc]}, replay {actual[rr,cc]}. "
                                     "Original tolerance retained; evaluation blocked.")
                maximum=max(maximum,float(np.max(np.abs(expected-actual))))
                row_count+=len(positions)
                if (j+1)%16==0 or j+1==len(batches):
                    print(f"  {modes} replay batches {j+1}/{len(batches)}",flush=True)
            reports.append(dict(event=event,partition=part,mode=modes,batches=len(batches),
                    replayed_windows=row_count,max_absolute_difference=maximum,
                    score_columns=len(columns),raw_common_inputs_identical=True))
    require(checked_mismatches==len(mismatch) and checked_new==len(new_only),
            "Incomplete mismatch and new-window replay coverage")
    pd.DataFrame(reports).to_csv(OUT/"targeted_replay_audit.csv",index=False)
    print(f"[PASS] All {checked_mismatches} discrepant old/common rows and {checked_new} added rows "
          f"verified through original batch contexts; changed batch membership for "
          f"{context_changed}/{checked_mismatches} discrepant rows",flush=True)
    return dict(discrepant_common_rows_replayed=checked_mismatches,new_operational_rows_replayed=checked_new,
                discrepant_rows_with_changed_batch_membership=context_changed,
                old_batch_windows_replayed=sum(r["replayed_windows"] for r in reports if r["mode"]=="old"),
                corrected_batch_windows_replayed=sum(r["replayed_windows"] for r in reports if r["mode"]=="corrected"),
                current_checkpoint_sha256={str(f.relative_to(ROOT)):sha256(f) for f in [df/"model.pt",pf/"model.pt"]},
                source_hashes=source_hashes,torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0))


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


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", default="results/phase15b/20261210_131911_732214")
    args = parser.parse_args()
    cache = (ROOT / args.cache).resolve()
    # Refuse an arbitrary location; this is a recovery of an existing 15B cache.
    require(cache.parent == (R / "phase15b").resolve(), "Expected a Phase 15B run directory")
    OUT = R / "phase15b_recovery" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    print("PHASE 15B TARGETED RECOVERY | validation only | frozen models; no training", flush=True)
    print("Source:", cache, flush=True)
    try:
        scores, inventory, cov, summary = verify_cache(cache)
        cov.to_csv(OUT / "coverage_comparison.csv", index=False)
        evaluate(scores, inventory)
        comparison = pd.read_csv(OUT / "score_policy_comparison.csv")
        require(len(comparison) == 84, f"Unexpected policy count: {len(comparison)}")
        require(len(pd.read_csv(OUT / "score_event_details.csv")) == 84 * len(inventory),
                "Incomplete event detail output")
        summary.update(status="PHASE15B_TARGETED_RECOVERY_COMPLETED",
                       score_configurations=len(comparison),
                       source_cache=str(cache.relative_to(ROOT)),
                       runtime_seconds=time.perf_counter() - begin,
                       limitations=[
                           "Validation-only exploratory scoring; no final policy chosen.",
                           "Common-score discrepancies and added operational windows independently replayed using original batch layouts. Other score variants on unchanged windows were not independently rescored.",
                           "Separate curated traces, not a continuous live stream.",
                           "No independent test or benchmark-superiority claim.",
                           "Original run and checkpoint files were not modified."
                       ])
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\nPHASE 15B TARGETED RECOVERY COMPLETED", flush=True)
        print("Results:", OUT, flush=True)
    except Exception as exc:
        print("\n[FAIL]", str(exc), flush=True)
        (OUT / "audit_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("Diagnostic saved:", OUT / "audit_failure.txt", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
