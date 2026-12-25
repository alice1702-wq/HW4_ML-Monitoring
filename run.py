"""Train once, simulate drift, produce reproducible monitoring artifacts."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
import pandas as pd
from catboost import CatBoostClassifier
from src.data import load_data, split_data, scenarios, FEATURES, CAT, SEED
from src.metrics import quality, fairness
from src.drift import additional_tests, evidently_report
from src.plots import plot_all

ROOT=Path(__file__).resolve().parent
def run(data_path,output):
    metrics=output/"metrics"; ev=output/"evidently"
    for p in (metrics,ev): p.mkdir(parents=True,exist_ok=True)
    raw=load_data(data_path)
    train,ref,pool=split_data(raw)
    model=CatBoostClassifier(iterations=350,depth=4,learning_rate=.05,loss_function="Logloss",
        random_seed=SEED,verbose=False,thread_count=2,allow_writing_files=False)
    model.fit(train[FEATURES],train.survived,cat_features=CAT)
    model.save_model(str(output/"model.cbm"))
    def predict(frame):
        x=frame.copy(); x["score"]=model.predict_proba(x[FEATURES])[:,1]; x["prediction"]=(x.score>=.5).astype(int); return x
    windows={name:predict(x) for name,x in {"reference":ref,**scenarios(pool)}.items()}
    qt=pd.DataFrame({name:quality(x) for name,x in windows.items()}).T
    qt["delta_f1_reference"]=qt.f1-qt.loc["reference","f1"]
    qt["delta_f1_baseline"]=qt.f1-qt.loc["baseline","f1"]
    qt.to_csv(metrics/"quality.csv",index_label="scenario")
    allgroups={}; summary={}; tests=[]; signals=[]
    for name,frame in windows.items():
        allgroups[name],summary[name]=fairness(frame)
        if name!="reference":
            tests.append(additional_tests(windows["reference"],frame).assign(scenario=name))
            report=evidently_report(windows["reference"],frame,ev/name)
            for item in report["metrics"]:
                c=item["config"]
                if "column" not in c:
                    continue
                method=c["method"]; value=item["value"]; threshold=c["threshold"]
                is_p="p_value" in method
                signals.append(dict(scenario=name,column=c["column"],method=method,value=value,threshold=threshold,
                                    drift_flag=value < threshold if is_p else value >= threshold))
    group=pd.concat(allgroups,names=["scenario","sex"])
    group.to_csv(metrics/"fairness_groups.csv")
    pd.DataFrame(signals).to_csv(metrics/"evidently_signals.csv",index=False)
    pd.DataFrame(summary).T.to_csv(metrics/"fairness_summary.csv",index_label="scenario")
    pd.concat(tests,ignore_index=True).to_csv(metrics/"additional_drift_tests.csv",index=False)
    paired={}
    for name,before,after in [("age_drift","baseline","age_drift"),("combined_drift","target_drift","combined_drift")]:
        delta=(windows[after].age-windows[before].age).dropna()
        paired[name]={"n_age_observed":int(len(delta)),"mean_delta_years":float(delta.mean()),
                      "min_delta_years":float(delta.min()),"max_delta_years":float(delta.max())}
    (metrics/"paired_age_shift.json").write_text(json.dumps(paired,indent=2),encoding="utf-8")
    plotting=output/"figures"; plot_all(windows,qt,group,plotting)
    # Operational tolerance fixed at five absolute F1 points below the clean current control.
    threshold=round(max(0.0,float(qt.loc["baseline","f1"])-.05),10)
    payload=dict(reference_f1=float(qt.loc["reference","f1"]),baseline_f1=float(qt.loc["baseline","f1"]),
        threshold=threshold,scenarios={name:{"f1":float(qt.loc[name,"f1"]),"n":int(qt.loc[name,"n"])}
            for name in windows if name!="reference"})
    tmp=metrics/"monitoring.tmp"; tmp.write_text(json.dumps(payload,indent=2),encoding="utf-8"); tmp.replace(metrics/"monitoring.json")
    schema=dict(n=len(raw),columns=list(raw.columns),missing=raw.isna().sum().to_dict(),sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        unique_ids=int(raw.passengerid.nunique()),duplicate_feature_rows=int(raw[FEATURES].duplicated().sum()),
        splits={name:{"n":len(frame),"positive_rate":float(frame.survived.mean())} for name,frame in {"train":train,"reference":ref,"current_pool":pool}.items()},
        seed=SEED,features=FEATURES,python=platform.python_version(),packages={p:version(p) for p in ["numpy","pandas","scipy","scikit-learn","catboost","matplotlib","evidently","prometheus-client","requests"]})
    (metrics/"dataset.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    print(qt.round(4).to_string())
    print("Evidently: 4 reports saved; alert threshold",threshold)
    return payload

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data/titanic.csv")
    p.add_argument("--output",type=Path,default=ROOT/"reports")
    a=p.parse_args()
    run(a.data,a.output)
