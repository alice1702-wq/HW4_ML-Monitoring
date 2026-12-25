"""Evidently reports and additional explicitly separate hypothesis tests."""
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from src.data import FEATURES, CAT, NUM

def additional_tests(ref,cur):
    rows=[]
    for c in NUM+["score"]:
        a,b=ref[c].dropna(),cur[c].dropna()
        s,p=ks_2samp(a,b)
        rows.append(dict(column=c,method="KS",statistic=s,p_value=p,n_reference=len(a),n_current=len(b)))
    for c in CAT+["survived","prediction"]:
        t=pd.concat([ref[c].value_counts(),cur[c].value_counts()],axis=1).fillna(0)
        if len(t)<2: continue
        s,p,_,e=chi2_contingency(t.T,correction=False)
        rows.append(dict(column=c,method="chi-square",statistic=s,p_value=p,n_reference=len(ref),n_current=len(cur),min_expected=e.min()))
    df=pd.DataFrame(rows)
    df["raw_flag"]=df.p_value<0.05
    # Within each comparison, conservative Bonferroni across the family of tested columns.
    df["corrected_flag"]=df.p_value<0.05/len(df)
    df["corrected_alpha"]=0.05/len(df)
    return df.sort_values("p_value")

def evidently_report(ref,cur,path):
    cols=FEATURES+["score","prediction","survived"]
    schema=DataDefinition(numerical_columns=NUM+["score"],categorical_columns=CAT+["prediction","survived"])
    def dataset(x):
        x=x[cols].copy()
        for col in ["prediction","survived"]:
            x[col]=x[col].astype(str)
        return Dataset.from_pandas(x,data_definition=schema)
    snap=Report([DataDriftPreset(per_column_method={"embarked":"jensenshannon","parch":"jensenshannon"},per_column_threshold={"embarked":0.1,"parch":0.1})]).run(current_data=dataset(cur),reference_data=dataset(ref))
    snap.save_html(str(path.with_suffix(".html")))
    raw=snap.json()
    path.with_suffix(".json").write_text(raw,encoding="utf-8")
    return json.loads(raw)
