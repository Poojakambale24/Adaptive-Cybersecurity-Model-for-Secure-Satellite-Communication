"""Phase 16F: one locked follow-up on the PREVIOUSLY SEEN Mission 1 test.

This is RETROSPECTIVE / EXPLORATORY, not an independent held-out confirmation.
The original Phase 16B results are preserved unchanged. Select configurations
from 16E train/validation evidence before reading old test files, score once,
report all selected conditions, and do not tune on these results.
"""
from pathlib import Path
from datetime import datetime
import importlib.util
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
E=R/"phase16e"/"20261219_080444_322436"
IFRUN=R/"phase16a"/"20261215_063559_970976"
REPLAY=R/"phase15b_recovery"/"20261215_062914_307429"
CACHE=R/"phase15b"/"20261210_131911_732214"
META=["kind","event","partition","start_ns","end_ns","offset","onset_ns"]
KINDS=("operational","manipulation","replay")
FAMILIES=("Isolation Forest","DTAAD","PatchAD","Statistical")
ORIGINAL={"Isolation Forest":"IF_primary_budget_reference","DTAAD":"DTAAD_adaptive_primary",
          "PatchAD":"PatchAD_fixed_primary","Statistical":"Statistical_fixed_reference"}
OUT=None

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(p):return json.loads(p.read_text(encoding="utf-8"))

def read_frame(p):return pd.read_csv(p,dtype={"kind":"string","event":"string","partition":"string"})

def plain(d):return {k:(None if pd.isna(v) else v.item() if hasattr(v,"item") else v) for k,v in d.items()}

def load_e():
    path=ROOT/"16E_level_robustness_validation.py"
    spec=importlib.util.spec_from_file_location("validated_robustness_helpers",path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def select(robust):
    # Replicate the validation ranking displayed by Phase 16E among eligible
    # centered candidates for the three trained families. Statistical shift
    # is the non-neural reference. Report an additional low-FPR point for each
    # family when distinct, even if its validation operational recall is lower.
    out=[]
    for f in FAMILIES:
        g=robust[robust.family.eq(f)&robust.all_scenarios_budget_met].copy()
        if f!="Statistical":g=g[g.representation.str.startswith("centered")]
        else:g=g[g.candidate.eq("Statistical_shift")]
        require(len(g)>0,f"No budget-eligible validation candidate for {f}")
        g=g.sort_values(["min_operational_detected","min_replay_recall","worst_case_fpr",
                         "clean_operational_median_delay_seconds","candidate","target_fpr"],
                         ascending=[False,False,True,True,True,True],kind="stable")
        best=g.iloc[0];out.append((best,"primary"))
        low=g.sort_values(["worst_case_fpr","min_operational_detected","min_replay_recall",
                          "clean_operational_median_delay_seconds","candidate","target_fpr"],
                          ascending=[True,False,False,True,True,True],kind="stable").iloc[0]
        if (low.candidate,float(low.target_fpr))!=(best.candidate,float(best.target_fpr)):
            out.append((low,"secondary_low_fpr"))
    return out

def validate_policy(m,model_helper,meta,inventory,candidate,row,cal,scen_banks,saved):
    # Reproduce clean + shifted validation metrics for every selected rule.
    a,b,family,rep=m.SPECS[candidate]
    rawcal,centeredcal=cal
    bank=(centeredcal if rep.startswith("centered") else rawcal).copy()
    bank["stat_shift"]=rawcal["stat_shift"]
    ref=m.fusion(bank,bank,a,b)
    target=float(row.target_fpr);theta=float(np.quantile(ref,1-target,method="higher"))
    for scenario,(raw,centered) in scen_banks.items():
        part=(centered if rep.startswith("centered") else raw).copy()
        part["stat_shift"]=raw["stat_shift"]
        values=m.fusion(bank,part,a,b);alert=values>theta
        got,_=m.policy_metrics(model_helper.measure,meta,inventory,alert,candidate,target)
        match=saved[(saved.candidate.eq(candidate))&np.isclose(saved.target_fpr,target,rtol=0,atol=1e-12)&saved.scenario.eq(scenario)]
        require(len(match)==1,f"Missing validation row: {candidate} {target} {scenario}")
        expect=match.iloc[0]
        require(np.isclose(theta,expect.initial_threshold,atol=1e-12,rtol=1e-10),"Validation threshold changed")
        keys=["normal_windows","normal_fp","normal_fpr"]+[k+"_"+field for k in KINDS for field in
            ("events","covered","detected","recall","median_delay_seconds","pre_alert_events")]
        for k in keys:
            require(np.isclose(got[k],expect[k],rtol=1e-10,atol=1e-12,equal_nan=True),
                    f"{candidate} {target} {scenario}: validation {k} mismatch")
    return bank,theta

def main():
    global OUT
    OUT=R/"phase16f"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    print("PHASE 16F | RETROSPECTIVE previously seen test | validation-locked rules | NOT independent",flush=True)
    try:
        require(torch.cuda.is_available(),"CUDA unavailable")
        summary=read_json(E/"summary.json")
        require(summary["status"]=="PHASE16E_VALIDATION_COMPLETED" and summary["validation_only"] and not summary["independent_test_accessed"],"Phase 16E not completed")
        protocol=read_json(E/"experiment_config.json")
        m=load_e();mh=m.load_module();helper=mh.load_helper()
        anchor=np.asarray(protocol["anchor"],dtype=float)
        require(anchor.shape==(3,) and np.isfinite(anchor).all(),"Invalid training anchor")
        require(protocol["first_half_samples"]==m.PREFIX and protocol["specs"]=={k:list(v) for k,v in m.SPECS.items()},"Experiment protocol changed")
        saved=pd.read_csv(E/"validation_scenario_metrics.csv")
        robust=pd.read_csv(E/"robustness_summary.csv")
        recalculated=m.summarize(saved)
        require(len(robust)==44 and len(saved)==132 and len(robust[robust.all_scenarios_budget_met])==13,"Unexpected Phase 16E counts")
        pd.testing.assert_frame_equal(robust,recalculated,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)
        chosen=select(robust)
        # Audit unchanged validation inputs and model checkpoints.
        ifsum=read_json(IFRUN/"summary.json");rec=read_json(REPLAY/"summary.json")
        require(sha(IFRUN/"rolling_input_manifest.csv")==ifsum["rolling_input_manifest_sha256"],"Validation manifest changed")
        require(sha(CACHE/"event_inventory.csv")==rec["input_sha256"]["new_inventory"],"Validation events changed")
        require(sha(CACHE/"statistical_reference.npz")==rec["input_sha256"]["statistical_reference"],"Statistical reference changed")
        for p,h in rec["targeted_replay"]["current_checkpoint_sha256"].items():require(sha(ROOT/p)==h,f"DL weights changed: {p}")
        frame=read_frame(IFRUN/"rolling_input_manifest.csv")
        val=frame[frame.partition.eq("evaluation")].reset_index(drop=True)
        cal_count=int((frame.partition.eq("calibration")&frame.kind.eq("normal")).sum())
        vi=read_frame(CACHE/"event_inventory.csv");vi=vi[vi.partition.eq("evaluation")]
        rawcal=pd.read_csv(E/"calibration_raw_scores.csv");ccal=pd.read_csv(E/"calibration_centered_scores.csv")
        require(len(rawcal)==len(ccal)==cal_count and cal_count==protocol["calibration_windows"],"Calibration size changed")
        scen_banks={}
        for name in m.SCENARIOS:
            raw=pd.read_csv(E/(name+"_raw_scores.csv"));cen=pd.read_csv(E/(name+"_centered_scores.csv"))
            require(len(raw)==len(cen)==len(val)==protocol["evaluation_windows"],f"Scenario {name}: size changed")
            require(raw.columns.tolist()==cen.columns.tolist()==m.SCORE_KEYS,"Unexpected score bank columns")
            scen_banks[name]=(raw,cen)
        configs=[];refs={}
        for row,role in chosen:
            c=str(row.candidate);target=float(row.target_fpr)
            bank,theta=validate_policy(m,mh,val,vi,c,row,(rawcal,ccal),scen_banks,saved)
            cid=f"{c}_q{int(round(target*100)):02d}"
            a,b,f,rep=m.SPECS[c]
            cfg=dict(config_id=cid,candidate=c,family=f,representation=rep,role=role,
                     score=c,policy="fixed",nominal_calibration_target=target,initial_threshold=theta,
                     score_spec=dict(primary=a,statistical_component=b),validation_metrics=plain(row.to_dict()))
            configs.append(cfg);refs[cid]=bank
        print("\nLOCKED CONFIGURATIONS (selected solely from Phase 16E validation)",flush=True)
        print(pd.DataFrame([dict(config_id=c["config_id"],role=c["role"],
            worst_validation_fpr=c["validation_metrics"]["worst_case_fpr"],
            minimum_validation_replay=c["validation_metrics"]["min_replay_recall"],
            minimum_validation_operational=c["validation_metrics"]["min_operational_detected"]) for c in configs]).to_string(index=False),flush=True)
        plan=dict(status="RETROSPECTIVE_RULES_LOCKED_BEFORE_NEW_SCORING",independent_test_claim=False,
           prior_test_already_seen=True,centering_anchor=anchor.tolist(),prefix=m.PREFIX,
           selection_rule="Among validation-budget-eligible centered rules, primary ranks by minimum operational event detections, minimum replay recall, worst FPR and clean delay; secondary lowest worst FPR if distinct. Statistical shift reference retained.",
           config_ids=[c["config_id"] for c in configs],configurations=configs,
           phase16e_evidence_sha256={p.name:sha(p) for p in E.glob("*.csv")},
           experiment_config_sha256=sha(E/"experiment_config.json"),
           note="No new rule choice after inspecting retrospective test outputs. Fresh unseen data are needed to validate improvement independently.")
        (OUT/"retrospective_policy_lock.json").write_text(json.dumps(plan,indent=2,allow_nan=False),encoding="utf-8")
        print("[PASS] Selected rules reproduce 16E validation outcomes; configuration saved before reading old test files",flush=True)
        del scen_banks,rawcal,ccal,frame,val,vi
        # Previously observed Phase 16B source is read only, never modified.
        testdir=None;testsum=None
        for p in sorted((R/"phase16b").glob("*/summary.json"),reverse=True):
            z=read_json(p)
            if z.get("status")=="PHASE16B_INDEPENDENT_TEST_COMPLETED":
                testdir=p.parent;testsum=z;break
        require(testdir is not None,"No completed Phase 16B run")
        print("Retrospective test source:",testdir,flush=True)
        for f,k in [("test_rolling_inputs.npz","test_input_sha256"),("test_input_manifest.csv","test_manifest_sha256"),("test_policy_alerts.npz","test_alerts_sha256")]:
            require(sha(testdir/f)==testsum[k],f"Original source {f} changed")
        tm=read_frame(testdir/"test_input_manifest.csv");inv=read_frame(testdir/"test_event_inventory.csv")
        old_scores=read_frame(testdir/"test_score_bank.csv")
        pd.testing.assert_frame_equal(tm[META],old_scores[META],check_dtype=False,check_exact=True)
        require(tm.partition.eq("evaluation").all() and len(tm)==testsum["input_windows"],"Unexpected prior test partition")
        require(inv.kind.value_counts().to_dict()==testsum["events"],"Test inventory changed")
        with np.load(testdir/"test_rolling_inputs.npz",allow_pickle=False) as z:X=z["X"]
        require(X.shape==(len(tm),20,3) and np.isfinite(X).all(),"Invalid test inputs")
        model,extract,_,ifpath=helper.load_if()
        require(sha(ifpath)==ifsum["if_checkpoint_sha256"],"IF checkpoint changed")
        dl=mh.load_scoring_models()
        print("Scoring previously observed test with the locked centered input transformation",flush=True)
        center_bank=m.score_bank(m.center(X,anchor),dl,helper,model,extract,"retrospective centered");del X
        raw=old_scores[m.SCORE_KEYS].copy()
        all_scores=tm.copy()
        for k in m.SCORE_KEYS:all_scores["centered_"+k]=center_bank[k]
        all_scores.to_csv(OUT/"retrospective_score_bank.csv",index=False)
        rows=[];details=[];alerts_bank=[];threshold_bank=[];trace=tm.copy()
        for c in configs:
            cid=c["config_id"]
            a=c["score_spec"]["primary"];b=c["score_spec"]["statistical_component"]
            bank=refs[cid];part=(center_bank if c["representation"].startswith("centered") else raw).copy()
            part["stat_shift"]=raw["stat_shift"] # Same raw short-term statistic as 16E.
            values=m.fusion(bank,part,a,b);th=float(c["initial_threshold"]);alert=values>th
            row,detail=mh.measure(tm,inv,alert,c)
            row.update(candidate=c["candidate"],family=c["family"],representation=c["representation"],initial_threshold=th)
            rows.append(row);details.extend(detail);alerts_bank.append(alert)
            threshold_bank.append(np.full(len(tm),th,dtype=float))
            trace[cid+"_score"]=values;trace[cid+"_threshold"]=th;trace[cid+"_alert"]=alert.astype(np.int8)
        table=pd.DataFrame(rows)
        table.to_csv(OUT/"retrospective_metrics.csv",index=False)
        pd.DataFrame(details).to_csv(OUT/"retrospective_event_details.csv",index=False)
        trace.to_csv(OUT/"retrospective_trace_outputs.csv",index=False)
        np.savez_compressed(OUT/"retrospective_alerts.npz",config_ids=np.asarray([c["config_id"] for c in configs]),
                            alerts=np.asarray(alerts_bank,dtype=bool),thresholds=np.asarray(threshold_bank,dtype=float))
        old=pd.read_csv(testdir/"test_policy_metrics.csv").set_index("config_id")
        comparisons=[]
        for c in configs:
            new=table[table.config_id.eq(c["config_id"])].iloc[0];orig=old.loc[ORIGINAL[c["family"]]]
            comparisons.append(dict(family=c["family"],role=c["role"],original_config=ORIGINAL[c["family"]],
                retrospective_config=c["config_id"],original_fpr=orig.normal_fpr,retrospective_fpr=new.normal_fpr,
                fpr_reduction_pp=100*(orig.normal_fpr-new.normal_fpr),
                original_operational_detected=int(orig.operational_detected),retrospective_operational_detected=int(new.operational_detected),
                original_operational_median_delay_seconds=orig.operational_median_delay_seconds,
                retrospective_operational_median_delay_seconds=new.operational_median_delay_seconds,
                original_manipulation_recall=orig.manipulation_recall,retrospective_manipulation_recall=new.manipulation_recall,
                original_replay_recall=orig.replay_recall,retrospective_replay_recall=new.replay_recall,
                original_window_f1=orig.window_f1,retrospective_window_f1=new.window_f1))
        comp=pd.DataFrame(comparisons)
        comp.to_csv(OUT/"original_vs_retrospective_comparison.csv",index=False)
        print("\nRETROSPECTIVE RESULTS (all locked configurations; NOT independent)",flush=True)
        cols=["config_id","normal_fpr","window_precision","window_recall","window_f1","operational_detected","operational_events",
             "operational_median_delay_seconds","manipulation_recall","replay_recall","replay_pre_alert_events"]
        print(table[cols].to_string(index=False),flush=True)
        print("\nORIGINAL VS LOCKED PRIMARY FOLLOW-UP",flush=True)
        print(comp[comp.role.eq("primary")][["family","original_fpr","retrospective_fpr","fpr_reduction_pp",
            "original_operational_detected","retrospective_operational_detected","original_replay_recall","retrospective_replay_recall"]].to_string(index=False),flush=True)
        end=dict(status="PHASE16F_RETROSPECTIVE_CHECK_COMPLETED",independent_test_claim=False,
                 source=str(testdir.relative_to(ROOT)),source_input_sha256=testsum["test_input_sha256"],
                 source_manifest_sha256=testsum["test_manifest_sha256"],alerts_sha256=sha(OUT/"retrospective_alerts.npz"),
                 config_lock_sha256=sha(OUT/"retrospective_policy_lock.json"),windows=len(tm),
                 config_ids=[c["config_id"] for c in configs],runtime_seconds=time.perf_counter()-start,
                 limitations=["Post-test diagnostic follow-up on previously examined test data; not fresh independent evidence.",
                   "No further threshold selection or tuning based on these outcomes.",
                   "Original Phase 16B results remain the independent baseline.",
                   "Centering may suppress persistent absolute-level anomalies; normal candidates are not certified clean.",
                   "Fresh unseen data needed for an independent confirmation of the proposed fix."])
        (OUT/"summary.json").write_text(json.dumps(end,indent=2,allow_nan=False),encoding="utf-8")
        print("\nPHASE 16F COMPLETED",flush=True);print("Results:",OUT,flush=True)
    except Exception as exc:
        (OUT/"audit_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("[FAIL]",exc,flush=True);print("Diagnostic:",OUT/"audit_failure.txt",flush=True)
        raise SystemExit(1) from exc

if __name__=="__main__":main()
