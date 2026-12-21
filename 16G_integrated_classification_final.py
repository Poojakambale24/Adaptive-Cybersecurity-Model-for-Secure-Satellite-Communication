"""Phase 16G: frozen classifier + original and retrospective detector outputs.

No training, threshold tuning, detector rerun, or test-driven policy selection.
The three-class classifier recognizes experimental anomaly patterns, not the
cause of a real incident. Normal-candidate false alerts are explicitly counted.
"""
from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix,
    precision_recall_fscore_support,
)

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
CLASSDIR=R/"phase12a"
MODEL=CLASSDIR/"best_classifier.json"
SOURCE_HASH="8472a6e454b1ebcc9e95a64d4ecdf9b760cf835e326a2a9ce6cfd983bea2a550"
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
KINDS=("operational","manipulation","replay")
NAMES={0:"normal_candidate_or_no_alert",1:"operational_pattern",2:"manipulation_pattern",
       3:"replay_pattern",4:"uncertain_alert"}
PRIMARY=("IF_primary_budget_reference","DTAAD_adaptive_primary","PatchAD_fixed_primary","Statistical_fixed_reference")
OUT=None

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha256(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(p): return json.loads(p.read_text(encoding="utf-8"))

def matching_run(folder, filename, expected):
    matches=[]
    for p in sorted(folder.glob("*/"+filename),reverse=True):
        try:
            s=read_json(p)
            if s.get("status")==expected: matches.append((p.parent,s))
        except (OSError,ValueError): continue
    require(bool(matches),f"No successful prior run in {folder}")
    return matches[0]

def load_classifier():
    source=(ROOT/"12A_classification_decision_layer.py").read_text(encoding="utf-8-sig")
    require(hashlib.sha256(source.encode()).hexdigest()==SOURCE_HASH,"Reviewed classifier source changed")
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="extract_features"]
    require(len(nodes)==1 and not nodes[0].decorator_list,"Invalid feature definition")
    scope={"np":np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"reviewed_features","exec"),scope)
    ext=scope["extract_features"]
    cfg=read_json(CLASSDIR/"classification_summary.json")
    names=read_json(CLASSDIR/"feature_names.json")
    require(cfg["validation_used_for_model_selection"] and not cfg["test_data_used"],"Invalid classifier selection protocol")
    require(cfg["features"]==51 and len(names)==51,"Classifier feature count changed")
    audit, _=matching_run(R/"phase14b","audit_summary.json","VALIDATION_REPLAY_PASSED")
    hashes={str(k).replace("\\","/"):v for k,v in read_json(audit/"input_hashes.json").items()}
    model_hash=sha256(MODEL)
    require(hashes.get("results/phase12a/best_classifier.json")==model_hash,"Classifier not identical to audited checkpoint")
    model=xgb.XGBClassifier(n_jobs=4,device="cpu")
    model.load_model(MODEL)
    model.set_params(device="cpu",n_jobs=4)
    require(np.array_equal(model.classes_,[0,1,2]),"Unexpected classifier label ordering")
    def probability(X):
        out=[]
        for start in range(0,len(X),8192):
            x,feature_names=ext(X[start:start+8192])
            require(feature_names==names and x.shape[1]==51,"Classifier feature ordering changed")
            p=model.predict_proba(x)
            require(p.shape==(len(x),3) and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-5),"Invalid classifier probability")
            out.append(p)
        return np.concatenate(out)
    return probability,cfg,model_hash,audit

def fixed_data(split):
    with np.load(R/"phase9c"/f"{split}_official_anomalies.npz",allow_pickle=False) as z:
        op=z["X"].astype(np.float32)
    with np.load(R/"phase9b"/f"{split}_attacks.npz",allow_pickle=False) as z:
        a=z["X"].astype(np.float32); y=z["y"]
    groups=[op,a[y==2],a[y==3]]
    expected=[388,300,300] if split=="validation" else [345,300,300]
    require([len(g) for g in groups]==expected,"Unexpected fixed-window "+split+" counts")
    x=np.concatenate(groups); labels=np.repeat([1,2,3],[len(g) for g in groups])
    require(x.shape==(sum(expected),20,3) and np.isfinite(x).all(),"Invalid fixed-window data")
    return x,labels

def abstention_selection(y,p):
    conf=p.max(axis=1); pred=p.argmax(axis=1)+1
    rows=[]
    for threshold in np.arange(.35,1.00,.05):
        accepted=conf>=threshold
        rows.append(dict(threshold=float(threshold),coverage=float(accepted.mean()),
          selective_accuracy=float(accuracy_score(y[accepted],pred[accepted])) if accepted.any() else 0.,
          macro_f1_with_abstention=float(f1_score(y,np.where(accepted,pred,4),labels=[1,2,3],average="macro",zero_division=0)),
          accepted=int(accepted.sum()),uncertain=int((~accepted).sum()),
          **{k+"_coverage":float(accepted[y==i].mean()) for i,k in enumerate(KINDS,1)}))
    t=pd.DataFrame(rows)
    elig=t[(t.coverage>=.8)&(t.operational_coverage>=.8)&(t.manipulation_coverage>=.8)&(t.replay_coverage>=.8)]
    theta=float(elig.sort_values(["selective_accuracy","macro_f1_with_abstention","coverage"],ascending=False).iloc[0].threshold) if len(elig) else 1/3
    return theta,t

def standalone_metrics(y,p,theta,domain):
    pred=p.argmax(axis=1)+1; conf=p.max(axis=1)
    accepted=conf>=theta; selective=np.where(accepted,pred,4)
    row=dict(domain=domain,windows=len(y),accuracy=float(accuracy_score(y,pred)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        macro_f1=float(f1_score(y,pred,labels=[1,2,3],average="macro",zero_division=0)),
        confidence_threshold=theta,coverage=float(accepted.mean()),
        selective_accuracy=float(accuracy_score(y[accepted],pred[accepted])) if accepted.any() else None,
        macro_f1_with_abstention=float(f1_score(y,selective,labels=[1,2,3],average="macro",zero_division=0)))
    for i,k in enumerate(KINDS,1):
        mask=y==i
        row[k+"_windows"]=int(mask.sum())
        row[k+"_coverage"]=float(accepted[mask].mean()) if mask.any() else None
        row[k+"_correct_pattern_rate"]=float((selective[mask]==i).mean()) if mask.any() else None
    return row, pred, selective

def save_confusion(y,pred,path):
    m=confusion_matrix(y,pred,labels=[0,1,2,3,4])
    pd.DataFrame(m,index=[NAMES[i] for i in range(5)],columns=[NAMES[i] for i in range(5)]).to_csv(path)

def class_rows(y,pred,domain):
    pr,rc,f1,n=precision_recall_fscore_support(y,pred,labels=[0,1,2,3,4],zero_division=0)
    return [dict(domain=domain,class_id=i,class_name=NAMES[i],support=int(n[i]),
        predicted=int((pred==i).sum()),precision=float(pr[i]),recall=float(rc[i]),f1=float(f1[i]))
        for i in range(5)]

def integrated_metrics(frame,inventory,alerts,cls,y,valid,cid):
    pred=np.where(alerts,cls,0)
    yy=y[valid]; pp=pred[valid]
    normal=y==0; pos=valid&(y>0); typed=pos&alerts&(pred!=4)
    detected=pos&alerts; pre=~valid
    row=dict(config_id=cid,evaluation_windows=int(valid.sum()),
        accuracy=float(accuracy_score(yy,pp)),
        macro_f1_4class=float(f1_score(yy,pp,labels=[0,1,2,3],average="macro",zero_division=0)),
        normal_fpr=float(alerts[normal].mean()),
        normal_false_alerts=int((normal&alerts).sum()),
        normal_false_typed_alerts=int((normal&alerts&(pred!=4)).sum()),
        post_onset_anomaly_windows=int(pos.sum()),
        detected_anomaly_windows=int(detected.sum()),
        typed_anomaly_windows=int(typed.sum()),
        correct_typed_anomaly_windows=int((pos&(pred==y)).sum()),
        conditional_type_accuracy=float((pred[typed]==y[typed]).mean()) if typed.any() else None,
        type_coverage_among_detected=float(typed.sum()/detected.sum()) if detected.any() else None,
        overall_correct_anomaly_pattern_rate=float((pos&(pred==y)).sum()/pos.sum()) if pos.any() else None,
        uncertain_anomaly_alerts=int((pos&(pred==4)).sum()),
        missed_anomaly_windows=int((pos&~alerts).sum()),
        pre_onset_alert_windows=int((pre&alerts).sum()))
    event_rows=[]
    groups=frame.groupby(["kind","event"],sort=False).indices
    ends=frame.end_ns.to_numpy(dtype=np.int64)
    for i,k in enumerate(KINDS,1):
        group=inventory[inventory.kind==k]
        hit_count=correct_count=0
        for e in group.itertuples(index=False):
            ix=np.asarray(groups.get((k,str(e.event)),[]),dtype=np.int64)
            ix=ix[pos[ix]]
            hit=ix[alerts[ix]]; correct=ix[pred[ix]==i]
            first=int(ends[hit].min()) if len(hit) else None
            first_correct=int(ends[correct].min()) if len(correct) else None
            hit_count+=int(bool(len(hit)));correct_count+=int(bool(len(correct)))
            event_rows.append(dict(config_id=cid,kind=k,event=e.event,
                covered=bool(len(ix)),detected=bool(len(hit)),correct_pattern_detected=bool(len(correct)),
                first_detection_delay_seconds=(first-int(e.onset_ns))/1e9 if first is not None else None,
                first_correct_pattern_delay_seconds=(first_correct-int(e.onset_ns))/1e9 if first_correct is not None else None))
        row[k+"_events"]=len(group)
        row[k+"_detected"]=hit_count
        row[k+"_correct_pattern_events"]=correct_count
        row[k+"_correct_pattern_event_recall"]=correct_count/len(group) if len(group) else None
    return row,pred,event_rows

def main():
    global OUT
    OUT=R/"phase16g"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False); start=time.perf_counter()
    print("PHASE 16G | final integrated classification | original and retrospective tracks | CPU | no training",flush=True)
    try:
        folder,summary=matching_run(R/"phase16b","summary.json","PHASE16B_INDEPENDENT_TEST_COMPLETED")
        print("Source:",folder,flush=True)
        for file,key in [("test_rolling_inputs.npz","test_input_sha256"),("test_input_manifest.csv","test_manifest_sha256"),("test_policy_alerts.npz","test_alerts_sha256")]:
            require(sha256(folder/file)==summary[key],f"16B {file} changed")
        plan=read_json(folder/"frozen_test_policy_config.json")
        require(plan["status"]=="FROZEN_BEFORE_TEST", "Invalid detector freeze")
        policy_ids=[c["config_id"] for c in plan["configs"]]
        require(len(policy_ids)==14 and len(set(policy_ids))==14 and set(PRIMARY).issubset(policy_ids),"Unexpected frozen policy IDs")
        follow,follow_summary=matching_run(R/"phase16f","summary.json","PHASE16F_RETROSPECTIVE_CHECK_COMPLETED")
        require(follow_summary["independent_test_claim"] is False,"Follow-up evidence was incorrectly labeled")
        require(follow_summary["source"]==str(folder.relative_to(ROOT)) and
                follow_summary["source_input_sha256"]==summary["test_input_sha256"] and
                follow_summary["source_manifest_sha256"]==summary["test_manifest_sha256"],
                "Original and retrospective input sources differ")
        require(sha256(follow/"retrospective_alerts.npz")==follow_summary["alerts_sha256"] and
                sha256(follow/"retrospective_policy_lock.json")==follow_summary["config_lock_sha256"],
                "Retrospective artifacts changed")
        follow_plan=read_json(follow/"retrospective_policy_lock.json")
        require(follow_plan["status"]=="RETROSPECTIVE_RULES_LOCKED_BEFORE_NEW_SCORING" and
                follow_plan["independent_test_claim"] is False,"Invalid retrospective freeze")
        follow_ids=follow_plan["config_ids"]
        require(follow_ids==follow_summary["config_ids"]==[c["config_id"] for c in follow_plan["configurations"]] and
                len(follow_ids)==7 and len(set(follow_ids))==7 and not set(policy_ids)&set(follow_ids),"Unexpected retrospective IDs")
        follow_roles={c["config_id"]:c["role"] for c in follow_plan["configurations"]}
        follow_primary={k for k,v in follow_roles.items() if v=="primary"}
        require(len(follow_primary)==4,"Unexpected retrospective primary count")
        all_primary=set(PRIMARY)|follow_primary
        print("[PASS] Matched original and retrospective detector source and frozen artifacts",flush=True)
        probability,cfg,model_hash,audit=load_classifier()
        xv,yv=fixed_data("validation"); pv=probability(xv)
        theta=float(cfg["confidence_threshold"])
        require(np.isfinite(theta) and 1/3-1e-10<=theta<=1,"Invalid confidence threshold")
        val,_,_=standalone_metrics(yv,pv,theta,"archived_fixed_validation")
        for k in ["accuracy","balanced_accuracy","macro_f1"]:
            require(np.isclose(val[k],cfg["standalone_"+k],rtol=1e-10,atol=1e-10),f"Validation classifier {k} mismatch")
        reproduced_theta,ab=abstention_selection(yv,pv)
        require(np.isclose(reproduced_theta,theta,atol=1e-10,rtol=1e-10),"Confidence threshold not reproduced")
        saved=pd.read_csv(CLASSDIR/"abstention_threshold_comparison.csv")
        for c in ab.columns:
            require(np.allclose(saved[c].to_numpy(),ab[c].to_numpy(),atol=1e-10,rtol=1e-10),f"Validation abstention {c} mismatch")
        del xv,pv
        print(f"[PASS] Audited XGBoost checkpoint and validation scores reproduced | frozen confidence threshold={theta:.3f}",flush=True)
        freeze=dict(status="EXISTING_VALIDATION_CLASSIFIER_LOCKED",
            classifier_sha256=model_hash,source_sha256=SOURCE_HASH,feature_names_sha256=sha256(CLASSDIR/"feature_names.json"),
            classification_summary_sha256=sha256(CLASSDIR/"classification_summary.json"),audit_run=str(audit.relative_to(ROOT)),
            confidence_threshold=theta,detector_run=str(folder.relative_to(ROOT)),
            detector_plan_sha256=sha256(folder/"frozen_test_policy_config.json"),policy_ids=policy_ids,primary_ids=list(PRIMARY),
            retrospective_detector_run=str(follow.relative_to(ROOT)),retrospective_policy_lock_sha256=follow_summary["config_lock_sha256"],
            retrospective_policy_ids=follow_ids,retrospective_primary_ids=sorted(follow_primary),
            classifier_input="Original uncentered 20-step windows for both detector tracks; classifier trained on original features.",
            evidence_tracks={"original":"Phase 16B predeclared detection policies; frozen classifier evaluation",
                "retrospective":"Phase 16F post-test diagnostic follow-up; not independent"},
            rule="No detector alert: no alert. Alert: XGBoost predicted pattern if max uncalibrated score >= archived threshold; otherwise uncertain.",
            notes="No test retraining, threshold adjustment, or selection of a best test policy.")
        (OUT/"frozen_integration_config.json").write_text(json.dumps(freeze,indent=2),encoding="utf-8")
        print("[PASS] Integration config written before classifier test prediction",flush=True)
        xf,yf=fixed_data("test"); pf=probability(xf)
        fixed,raw,selective=standalone_metrics(yf,pf,theta,"fixed_window_test")
        save_confusion(yf,raw,OUT/"fixed_test_confusion_raw.csv")
        save_confusion(yf,selective,OUT/"fixed_test_confusion_abstention.csv")
        reports=class_rows(yf,raw,"fixed_window_test_raw")+class_rows(yf,selective,"fixed_window_test_abstention")
        pd.DataFrame(dict(true_label=yf,predicted_pattern=raw,confidence=pf.max(axis=1),decision=selective)).to_csv(OUT/"fixed_test_classifier_predictions.csv",index=False)
        del xf,pf
        frame=pd.read_csv(folder/"test_input_manifest.csv",dtype={"kind":"string","event":"string","partition":"string"})
        inventory=pd.read_csv(folder/"test_event_inventory.csv",dtype={"kind":"string","event":"string","partition":"string"})
        require(frame.columns.tolist()==META and frame.partition.eq("evaluation").all(),"Unexpected test manifest")
        require(not frame.duplicated(["kind","event","partition","offset"]).any(),"Duplicate test key")
        require(not inventory.duplicated(["kind","event"]).any(),"Duplicate event inventory")
        require({k:int(v) for k,v in inventory.kind.value_counts().items()}==summary["events"],"Event inventory counts differ")
        require(frame.kind.isin(("normal",)+KINDS).all(),"Unknown scenario")
        require(frame[frame.kind.ne("normal")][["kind","event","onset_ns"]].drop_duplicates().merge(inventory[["kind","event","onset_ns"]],on=["kind","event","onset_ns"],how="left",indicator=True)._merge.eq("both").all(),"Manifest/inventory mismatch")
        with np.load(folder/"test_rolling_inputs.npz",allow_pickle=False) as z: X=z["X"]
        require(X.shape==(len(frame),20,3) and len(X)==summary["input_windows"] and np.isfinite(X).all(),"Invalid rolling inputs")
        with np.load(folder/"test_policy_alerts.npz",allow_pickle=False) as z:
            ids=z["config_ids"].tolist(); alerts=z["alerts"]; thresholds=z["thresholds"]
        require(ids==policy_ids and alerts.shape==(14,len(X)) and alerts.dtype==bool and thresholds.shape==alerts.shape and np.isfinite(thresholds).all(),"Invalid Phase 16B policy arrays")
        with np.load(follow/"retrospective_alerts.npz",allow_pickle=False) as z:
            rid=z["config_ids"].tolist();ra=z["alerts"];rt=z["thresholds"]
        require(rid==follow_ids and ra.shape==(7,len(X)) and ra.dtype==bool and rt.shape==ra.shape and np.isfinite(rt).all(),"Invalid retrospective alert arrays")
        ids=ids+rid
        alerts=np.concatenate([alerts,ra],axis=0)
        thresholds=np.concatenate([thresholds,rt],axis=0)
        y=frame.kind.map({"normal":0,"operational":1,"manipulation":2,"replay":3}).to_numpy(dtype=int)
        valid=(y==0)|(frame.end_ns.to_numpy(dtype=np.int64)>=frame.onset_ns.to_numpy(dtype=np.int64))
        anomalies=valid&(y>0)
        print("Classifying all",len(X),"saved rolling telemetry windows (no model retraining)",flush=True)
        p=probability(X); del X
        raw=p.argmax(axis=1)+1; conf=p.max(axis=1); cls=np.where(conf>=theta,raw,4)
        rolling,raw_pos,cls_pos=standalone_metrics(y[anomalies],p[anomalies],theta,"rolling_post_onset_test")
        save_confusion(y[anomalies],raw_pos,OUT/"rolling_test_confusion_raw.csv")
        save_confusion(y[anomalies],cls_pos,OUT/"rolling_test_confusion_abstention.csv")
        reports+=class_rows(y[anomalies],raw_pos,"rolling_post_onset_test_raw")+class_rows(y[anomalies],cls_pos,"rolling_post_onset_test_abstention")
        pd.DataFrame([val,fixed,rolling]).to_csv(OUT/"standalone_classifier_metrics.csv",index=False)
        base=pd.concat([pd.read_csv(folder/"test_policy_metrics.csv"),
                        pd.read_csv(follow/"retrospective_metrics.csv")],ignore_index=True).set_index("config_id")
        require(base.index.is_unique and set(base.index)==set(ids),"Detector metrics configuration mismatch")
        rows=[];events=[];all_predictions=[]
        primary=frame.copy()
        primary["evaluation_eligible"]=valid
        primary["scenario_label"]=np.where(valid,y,-1)
        primary["classifier_raw_pattern"]=raw
        primary["classifier_max_score"]=conf
        primary["classifier_abstention_decision"]=cls
        for j,cid in enumerate(ids):
            row,pred,details=integrated_metrics(frame,inventory,alerts[j],cls,y,valid,cid)
            require(np.isclose(row["normal_fpr"],base.loc[cid,"normal_fpr"],atol=1e-12,rtol=1e-10),f"{cid}: detector FPR mismatch")
            for k in KINDS:
                require(row[k+"_detected"]==base.loc[cid,k+"_detected"],f"{cid}: detector event count mismatch")
            track="original" if cid in policy_ids else "retrospective"
            role=("primary" if cid in PRIMARY else "secondary") if track=="original" else follow_roles[cid]
            row.update(evaluation_track=track,policy_role=role)
            for d in details:d.update(evaluation_track=track,policy_role=role)
            rows.append(row);events.extend(details);all_predictions.append(pred)
            reports+=class_rows(y[valid],pred[valid],cid)
            if cid in all_primary:
                save_confusion(y[valid],pred[valid],OUT/f"{cid}_integrated_confusion.csv")
                primary[cid+"_alert"]=alerts[j].astype(np.int8)
                primary[cid+"_decision"]=pred
        table=pd.DataFrame(rows)
        table.to_csv(OUT/"integrated_test_metrics.csv",index=False)
        table[table.config_id.isin(all_primary)].to_csv(OUT/"primary_integrated_test_metrics.csv",index=False)
        table[table.evaluation_track.eq("original")].to_csv(OUT/"original_integrated_metrics.csv",index=False)
        table[table.evaluation_track.eq("retrospective")].to_csv(OUT/"retrospective_integrated_metrics.csv",index=False)
        pd.DataFrame(events).to_csv(OUT/"integrated_event_details.csv",index=False)
        pd.DataFrame(reports).to_csv(OUT/"classification_per_class_metrics.csv",index=False)
        primary.to_csv(OUT/"primary_integrated_trace_outputs.csv",index=False)
        np.savez_compressed(OUT/"integrated_decisions.npz",config_ids=np.asarray(ids),decisions=np.asarray(all_predictions,dtype=np.int8),
                            classifier_probabilities=p,valid=valid,labels=y)
        print("\nSTANDALONE CLASSIFIER RESULTS",flush=True)
        print(pd.DataFrame([val,fixed,rolling])[["domain","windows","accuracy","balanced_accuracy","macro_f1","coverage","selective_accuracy","macro_f1_with_abstention"]].to_string(index=False),flush=True)
        print("\nPRIMARY INTEGRATED RESULTS",flush=True)
        cols=["evaluation_track","config_id","macro_f1_4class","normal_fpr","normal_false_typed_alerts","conditional_type_accuracy","type_coverage_among_detected","overall_correct_anomaly_pattern_rate"]+[k+"_correct_pattern_events" for k in KINDS]
        print(table[table.config_id.isin(all_primary)][cols].to_string(index=False),flush=True)
        report=dict(status="PHASE16G_INTEGRATED_CLASSIFICATION_COMPLETED",source=str(folder.relative_to(ROOT)),
            retrospective_source=str(follow.relative_to(ROOT)),retrospective_independent_claim=False,
            original_policies=len(policy_ids),retrospective_policies=len(follow_ids),
            classifier_input="Original uncentered windows, frozen classifier; no classifier retraining",
            classifier_sha256=model_hash,frozen_confidence_threshold=theta,
            standalone=[val,fixed,rolling],rolling_windows=len(frame),evaluated_windows=int(valid.sum()),
            pre_onset_context_windows=int((~valid).sum()),event_inventory=summary["events"],policies=len(ids),
            runtime_seconds=time.perf_counter()-start,
            limitations=["Only three anomaly pattern classes were learned; the detector controls normal/no-alert decisions.",
             "Confidence scores are uncalibrated, not probabilities of a real cyberattack.",
             "Abstentions are counted as incorrect in overall macro F1; conditional accuracy excludes missed and abstained windows.",
             "Rolling input distribution and class mixture differ from fixed-window classification; do not directly equate these metrics.",
             "Pre-onset contextual windows excluded from type-classification metrics and counted separately.",
             "Normal candidates are not verified clean; repeated/overlapping rolling windows are not independent.",
             "Event-level correct pattern detection means at least one correctly typed post-onset alert, not definitive incident attribution.",
             "Original detector policies remain frozen; retrospective detector changes were diagnosed after the original test and are not independent evidence.",
             "No test-driven classifier retraining or confidence threshold changes; no additional detector selection."])
        (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print("\nPHASE 16G COMPLETED",flush=True);print("Results:",OUT,flush=True)
    except Exception as exc:
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",exc,flush=True);print("Diagnostic:",OUT/"audit_failure.txt",flush=True)
        raise SystemExit(1) from exc

if __name__=="__main__": main()
