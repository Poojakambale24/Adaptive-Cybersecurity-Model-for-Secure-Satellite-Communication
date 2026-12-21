"""Phase 14B: Checkpoint and validation replay audit (no training or test access).
Run from the existing project in .venv_models. Only writes a new phase14b run.

Uses reviewed definitions from the six original scripts without importing or
executing their module-level training, selection, or file-writing statements.
Joblib files are assumed to be the user's own trusted local checkpoints.
"""
import ast
import hashlib
import json
import math
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OUT = R / "phase14b" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 128
EPS = 1e-8
SOURCE_HASHES = {'10A2c_temporal_features.py': '794afda619f9a7c0417c7d5bf4253593e5fea2093a0057c7ea9abe84254934a1', '11A2_dtaad_model.py': '6f1fd0c624831bb465a42bf1144bc8ea2a7126a85672a187a0d0954a7f355fcf', '11A6_dtaad_advanced_optimization.py': 'b503eca667ca8ec02fb6c0da67562a013452fab1624362de5d15e7bcc2071c5b', '11B2_patchad_model.py': '5f9669775c2737c038786737eabaf21648b7052a409ca5ccbbb1b9200c4980bc', '11B3_patchad_training_optimization.py': 'c1ef696c6bf229c557c57afd0028e7d8ca0c5e6232fa43589dd08052e9e01a31', '12A_classification_decision_layer.py': '8472a6e454b1ebcc9e95a64d4ecdf9b760cf835e326a2a9ce6cfd983bea2a550'}
checks = []
comparisons = []
inventory = {}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check(name, callback):
    try:
        detail = callback()
        status = "PASS"
    except Exception as exc:
        status = "FAIL"
        detail = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    checks.append(dict(check=name, status=status, detail=str(detail)))
    print(f"[{status}] {name}: {detail}", flush=True)
    return status == "PASS"

def review(name, detail):
    checks.append(dict(check=name, status="REVIEW", detail=str(detail)))
    print(f"[REVIEW] {name}: {detail}", flush=True)

def verify_sources():
    for name, expected in SOURCE_HASHES.items():
        src = (ROOT / name).read_text(encoding="utf-8-sig")
        actual = hashlib.sha256(src.encode("utf-8")).hexdigest()
        require(actual == expected, f"{name} differs from reviewed source; stop and inspect.")
        inventory[name] = hash_file(ROOT / name)
    return "All six source files match reviewed text."

def definitions(filename, names, namespace=None):
    """Execute only explicitly selected reviewed class/function definitions."""
    env = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, math=math,
               BATCH=BATCH, DEVICE=DEVICE, EPS=EPS)
    if namespace:
        env.update(namespace)
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8-sig"))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                and n.name in names]
    require(set(n.name for n in selected) == set(names), f"Missing definitions in {filename}")
    for node in selected:
        require(not node.decorator_list, "Unexpected decorator")
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, "exec"), env)
    return env

def npz(path, keys):
    inventory[str(path.relative_to(ROOT))] = hash_file(path)
    with np.load(path, allow_pickle=False) as d:
        return [d[k] for k in keys]

def load_data():
    n, ns, ne = npz(R/"phase9a1/validation_normal.npz", ["X","start_ns","end_ns"])
    o, os, oe, ev = npz(R/"phase9c/validation_official_anomalies.npz",
                       ["X","start_ns","end_ns","event_id"])
    a, y, a_s, a_e = npz(R/"phase9b/validation_attacks.npz",
                       ["X","y","target_start_ns","target_end_ns"])
    groups = [n,o,a[y==2],a[y==3]]
    require([len(g) for g in groups] == [17868,388,300,300], "Validation counts changed")
    require(all(g.shape[1:] == (20,3) and np.isfinite(g).all() for g in groups), "Invalid windows")
    data = SimpleNamespace(
        raw=np.concatenate(groups), groups=[g.astype(np.float32) for g in groups],
        labels=np.concatenate([np.full(len(g), i, dtype=int) for i,g in enumerate(groups)]),
        rows=np.concatenate([np.arange(len(g)) for g in groups]),
        starts=np.concatenate([ns,os,a_s[y==2],a_s[y==3]]).astype(np.int64),
        ends=np.concatenate([ne,oe,a_e[y==2],a_e[y==3]]).astype(np.int64),
        events=np.concatenate([np.full(len(n),""),ev.astype(str),
                               np.full(300,""),np.full(300,"")]))
    data.val = np.concatenate(data.groups)
    return data

def read_scores(path, data, has_metadata=True):
    inventory[str(path.relative_to(ROOT))] = hash_file(path)
    df = pd.read_csv(path, dtype={"event_id":"string"} if has_metadata else None,
                     float_precision="round_trip")
    require(np.array_equal(df.label.to_numpy(), data.labels), f"{path.name}: label mismatch")
    if has_metadata:
        for col, expected in [("class_row",data.rows),("start_ns",data.starts),("end_ns",data.ends)]:
            require(np.array_equal(df[col].to_numpy(dtype=np.int64),expected),f"{col} mismatch")
        require(np.array_equal(df.event_id.fillna("").astype(str).to_numpy(),data.events),
                "Event ID mismatch")
    return df

def compare_score(model, method, actual, saved, rtol=1e-4, atol=1e-6):
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(saved, dtype=np.float64)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            f"Invalid score array: {model}/{method}")
    close = np.isclose(a,b,rtol=rtol,atol=atol)
    row = dict(model=model, method=method, windows=len(a),
               max_abs_error=float(np.max(np.abs(a-b))),
               outside_tolerance=int((~close).sum()),
               rtol=rtol, atol=atol)
    comparisons.append(row)
    return bool(close.all())

def counts(pred, labels):
    p = np.asarray(pred,dtype=bool)
    positive = labels!=0
    return dict(tp=int((p & positive).sum()),fp=int((p & ~positive).sum()),
                tn=int((~p & ~positive).sum()),fn=int((~p & positive).sum()))

def trusted_joblib(path):
    inventory[str(path.relative_to(ROOT))] = hash_file(path)
    return joblib.load(path)

def isolation_baseline(data):
    path=R/"phase10a/isolation_forest_seed42.joblib"
    m=trusted_joblib(path)
    x=data.raw.reshape(len(data.raw),60)
    require(m.n_features_in_==60,"Unexpected baseline feature dimension")
    score=-m.score_samples(x[:128])
    require(score.shape==(128,) and np.isfinite(score).all(),"Invalid baseline output")
    return "Checkpoint loaded; finite raw-feature smoke scores (not baseline metric reproduction)."

def isolation_optimized(data):
    root=R/"phase10a/temporal_features"
    cfg=read_json(root/"best_configuration.json")
    ext=definitions("10A2c_temporal_features.py",["extract_temporal_features"])["extract_temporal_features"]
    raw=data.raw.reshape(len(data.raw),60)
    rep=cfg["representation"]
    if rep=="tuned_raw":
        x=raw
    elif rep=="temporal":
        x=ext(data.raw)
    elif rep=="combined":
        x=np.concatenate([raw,ext(data.raw)],axis=1)
    else:
        raise ValueError(f"Unrecognized representation {rep}")
    m=trusted_joblib(root/"best_isolation_forest.joblib")
    require(x.shape[1]==m.n_features_in_==cfg["feature_count"],"Feature count mismatch")
    score=-m.score_samples(x)
    df=read_scores(root/"best_validation_scores.csv",data,False)
    ok=compare_score("Isolation Forest",rep,score,df.anomaly_score,rtol=1e-9,atol=1e-10)
    pred=score>=cfg["threshold"]
    cm=counts(pred,data.labels)
    require(ok,"Optimized IF score mismatch")
    require(np.array_equal(pred,df.prediction.to_numpy()),"IF prediction mismatch")
    for key,value in cm.items():
        require(value==cfg[key],f"IF {key} mismatch")
    return f"{rep}, {x.shape[1]} features, saved threshold reproduced; {cm}"

def stat_reference(root, data, source):
    # Recompute cheap statistical normalization from training normals alone.
    train,=npz(R/"phase9a1/train_normal.npz",["X"])
    require(train.shape==(18947,20,3) and np.isfinite(train).all(),"Train normal mismatch")
    feature=definitions(source,["telemetry_features"])["telemetry_features"]
    tf=feature(train.astype(np.float32))
    vf=feature(data.val)
    center=np.median(tf,axis=0)
    scale=np.maximum(np.quantile(tf,.75,axis=0)-np.quantile(tf,.25,axis=0),1e-4)
    td=np.abs((tf-center)/scale)
    vd=np.abs((vf-center)/scale)
    level_q95=np.quantile(td[:,:3].mean(axis=1),.95)
    stat_q95=np.quantile(td.mean(axis=1),.95)
    with np.load(root/"statistical_reference.npz",allow_pickle=False) as d:
        for key,value in dict(center=center,scale=scale,level_q95=level_q95,stat_q95=stat_q95).items():
            require(np.allclose(d[key],value,rtol=1e-9,atol=1e-10),f"{source}: {key} reference mismatch")
    return (np.log1p(vd[:,:3].mean(axis=1)/max(float(level_q95),EPS)),
            np.log1p(vd.mean(axis=1)/max(float(stat_q95),EPS)))

def load_model(model,path):
    inventory[str(path.relative_to(ROOT))]=hash_file(path)
    state=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.to(DEVICE).eval()

def compare_dl(name, folder, candidates, data):
    df=read_scores(folder/"validation_scores.csv",data)
    metadata={"class_row","label","class_name","start_ns","end_ns","event_id","binary_label"}
    require(set(df.columns)-metadata==set(candidates),"Saved candidate columns differ")
    ok=True
    for method,score in candidates.items():
        ok=compare_score(name,method,score,df[method]) and ok
    metrics=pd.read_csv(folder/"score_comparison.csv",float_precision="round_trip")
    discrepancies=[]
    for row in metrics.itertuples(index=False):
        s=candidates[row.method]
        cm=counts(s>=row.threshold,data.labels)
        expected={k:int(getattr(row,k)) for k in cm}
        old=counts(df[row.method].to_numpy()>=row.threshold,data.labels)
        if old!=expected:
            raise ValueError(f"Archived scores and metric counts disagree: {row.method}/{row.policy}")
        if cm!=expected:
            discrepancies.append(dict(method=row.method,policy=row.policy,
                                      saved=expected,replayed=cm))
    if discrepancies:
        (OUT/f"{name}_threshold_differences.json").write_text(
            json.dumps(discrepancies,indent=2),encoding="utf-8")
        review(f"{name} threshold boundary",f"{len(discrepancies)} archived threshold rows differ; inspect counts.")
    require(ok,f"{name}: candidate score differences outside tolerance; inspect score_comparison.csv")
    return f"{len(candidates)} score columns, {len(df)} windows, {len(metrics)} fixed-threshold metric rows checked."

def dtaad(data):
    root=R/"phase11a/advanced_optimization"
    folder=root/"V4_H5_MSE"
    cfg=read_json(folder/"training_summary.json")
    require(cfg["name"]=="V4_H5_MSE" and cfg["hidden"]==32 and cfg["horizon"]==5,"DTAAD configuration differs")
    arch=definitions("11A2_dtaad_model.py",["CausalConv1d","TemporalBlock","TemporalAttentionBranch"])
    source="11A6_dtaad_advanced_optimization.py"
    level,stat=stat_reference(root,data,source)
    env=definitions(source,["AdvancedSatelliteDTAAD","extract_errors","normalize","build_candidates"],
                    dict(Branch=arch["TemporalAttentionBranch"],level_norm=level,stat_norm=stat))
    m=load_model(env["AdvancedSatelliteDTAAD"](hidden=cfg["hidden"],horizon=cfg["horizon"]),folder/"model.pt")
    require(sum(p.numel() for p in m.parameters() if p.requires_grad)==cfg["parameters"],"DTAAD parameter count mismatch")
    # Causal forecast must be invariant to held-out target perturbation.
    with torch.inference_mode():
        x=torch.as_tensor(data.val[:8],device=DEVICE)
        changed=x.clone(); changed[:,-cfg["horizon"]:]+=10
        a,b=m(x),m(changed)
        for key in ("local","global","reconstruction"):
            require(torch.isfinite(a[key]).all().item() and torch.equal(a[key],b[key]),f"DTAAD target leak: {key}")
    err=np.concatenate([env["extract_errors"](m,g,cfg["horizon"]) for g in data.groups])
    with np.load(folder/"training_score_reference.npz",allow_pickle=False) as d:
        names=d["error_names"].astype(str).tolist()
        q95=d["error_q95"].astype(float)
    require(names==["forecast_mean","forecast_max","reconstruction_mean","reconstruction_max",
                    "masked_reconstruction_mean","masked_reconstruction_max","combined_mean",
                    "combined_max","channel_max"],"DTAAD error name/order mismatch")
    require(q95.shape==(9,) and np.isfinite(q95).all() and (q95>=0).all(),"Invalid DTAAD reference")
    env["error_names"]=names
    # normalize() uses only training q95; one-row reference reproduces the archived value exactly.
    candidates=env["build_candidates"](q95[None,:],err)
    return compare_dl("DTAAD",folder,candidates,data)

def patchad(data):
    root=R/"phase11b/training_optimization"
    folder=root/"P5_DENOISING"
    cfg=read_json(folder/"training_summary.json")
    require(cfg["name"]=="P5_DENOISING" and cfg["patches"]==[2,4,5] and cfg["hidden"]==32 and cfg["depth"]==2,
            "PatchAD configuration differs")
    arch=definitions("11B2_patchad_model.py",["TemporalPositionEncoding","AxisMixer","DualViewMixer",
                    "PatchScaleEncoder","SatellitePatchAD","symmetric_kl","anomaly_components"])
    source="11B3_patchad_training_optimization.py"
    level,stat=stat_reference(root,data,source)
    env=definitions(source,["extract_scores","normalize","build_candidates"],
                    dict(arch=SimpleNamespace(**arch),level_norm=level,stat_norm=stat))
    m=load_model(arch["SatellitePatchAD"](steps=20,channels=3,patch_sizes=tuple(cfg["patches"]),
                 hidden=cfg["hidden"],depth=cfg["depth"],dropout=.05),folder/"model.pt")
    require(sum(p.numel() for p in m.parameters() if p.requires_grad)==cfg["parameters"],"PatchAD parameter count mismatch")
    groups=[env["extract_scores"](m,g) for g in data.groups]
    v={k:np.concatenate([g[k] for g in groups]) for k in groups[0]}
    ref=read_json(folder/"score_reference.json")
    require(set(ref)==set(v) and all(np.isfinite(x) and x>=0 for x in ref.values()),"Invalid PatchAD reference")
    candidates=env["build_candidates"]({k:np.array([x]) for k,x in ref.items()},v)
    return compare_dl("PatchAD",folder,candidates,data)

def classifier(data):
    root=R/"phase12a"
    model_path=root/"best_classifier.json"
    inventory[str(model_path.relative_to(ROOT))]=hash_file(model_path)
    cfg=read_json(root/"classification_summary.json")
    ext=definitions("12A_classification_decision_layer.py",["extract_features"])["extract_features"]
    use=data.labels!=0
    x,names=ext(data.val[use])
    require(names==read_json(root/"feature_names.json") and x.shape[1]==51,"Classifier feature ordering mismatch")
    m=xgb.XGBClassifier()
    m.load_model(model_path)
    probability=m.predict_proba(x)
    require(probability.shape==(988,3) and np.isfinite(probability).all() and
            np.allclose(probability.sum(axis=1),1,atol=1e-5),"Classifier probability error")
    pred=probability.argmax(axis=1)
    y=data.labels[use]-1
    metrics=dict(standalone_accuracy=accuracy_score(y,pred),
                 standalone_balanced_accuracy=balanced_accuracy_score(y,pred),
                 standalone_macro_f1=f1_score(y,pred,average="macro"))
    for key,value in metrics.items():
        require(np.isclose(value,cfg[key],atol=1e-10,rtol=1e-10),f"Classifier {key}: saved {cfg[key]} vs replayed {value}")
    return str(metrics)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    print(f"PHASE 14B | device={DEVICE} | validation only | no training",flush=True)
    if check("Reviewed source identity",verify_sources):
        try:
            data=load_data()
            checks.append(dict(check="Validation data",status="PASS",detail="18856 windows; 17868 normal, 388 operational, 300 each attack"))
            print("[PASS] Validation data: 18856 windows",flush=True)
        except Exception as e:
            checks.append(dict(check="Validation data",status="FAIL",detail=str(e)))
            data=None
        if data is not None:
            for name,fn in [("Baseline IF smoke test",isolation_baseline),("Optimized IF validation replay",isolation_optimized),
                            ("DTAAD validation replay",dtaad),("PatchAD validation replay",patchad),
                            ("XGBoost validation replay",classifier)]:
                check(name,lambda fn=fn:fn(data))
    pd.DataFrame(checks).to_csv(OUT/"audit_checks.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"score_comparison.csv",index=False)
    status="FAIL_REVIEW_REQUIRED" if any(c["status"]=="FAIL" for c in checks) else (
        "NUMERICAL_REVIEW_REQUIRED" if any(c["status"]=="REVIEW" for c in checks) else "VALIDATION_REPLAY_PASSED")
    summary=dict(status=status,device=str(DEVICE),torch=torch.__version__,numpy=np.__version__,
                 xgboost=xgb.__version__,checks=checks,
                 limitations=["No test files accessed; no training or threshold selection performed.",
                    "DL normalization uses archived training-score q95; neural training reference not independently replayed.",
                    "Baseline IF is a smoke test only; adaptive/rolling replay and integrated classifier not verified here.",
                    "Validation reproduction does not establish generalization, attack realism, or full provenance."])
    (OUT/"audit_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"input_hashes.json").write_text(json.dumps(inventory,indent=2),encoding="utf-8")
    print("\nPHASE 14B SUMMARY")
    for status_name in ("PASS","FAIL","REVIEW"):
        print(f"{status_name}: {sum(c['status']==status_name for c in checks)}")
    print("Status:",status)
    print("Results:",OUT)
    if status!="VALIDATION_REPLAY_PASSED":
        raise SystemExit(1)

if __name__=="__main__":
    main()
