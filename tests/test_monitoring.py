import json
from pathlib import Path
import numpy as np
import pandas as pd
from prometheus_client import CollectorRegistry, generate_latest
from sklearn.metrics import f1_score
from exporter import ModelCollector
from src.data import load_data,split_data,scenarios

def test_split():
    data=load_data(Path("data/titanic.csv"))
    a,b,c=split_data(data)
    aa,bb,cc=split_data(data)
    for x,y in zip((a,b,c),(aa,bb,cc)):
        assert x.passengerid.tolist()==y.passengerid.tolist()
    assert len(set(a.passengerid)|set(b.passengerid)|set(c.passengerid))==sum(map(len,(a,b,c)))
    s=scenarios(c)
    assert len(s)==4 and all(len(x)==150 for x in s.values())
    assert s["target_drift"].survived.sum()==15
    for name,x in s.items():
        assert x.passengerid.is_unique
        assert x.survived.equals(c.set_index("passengerid").loc[x.passengerid,"survived"].set_axis(x.index))
    assert np.allclose((s["age_drift"].age-s["baseline"].age).dropna(),5)
    assert np.allclose((s["combined_drift"].age-s["target_drift"].age).dropna(),5)
    assert s["age_drift"].age.isna().equals(s["baseline"].age.isna())

def test_metrics():
    from src.metrics import quality,fairness
    frame=pd.DataFrame({"survived":[1,1,0,0],"prediction":[1,0,1,0],"score":[.9,.2,.6,.1],"sex":["female","male","male","female"]})
    q=quality(frame)
    assert q["f1"]==f1_score(frame.survived,frame.prediction)==.5
    assert q["accuracy"]==.5
    g,s=fairness(frame)
    assert s["DPD_female_minus_male"]==0 and s["EOD_female_minus_male"]==1

def test_exporter(tmp_path):
    p=tmp_path/"metrics.json"
    d={"reference_f1":.8,"baseline_f1":.7,"threshold":.65,"scenarios":{"baseline":{"f1":.7,"n":150},"combined_drift":{"f1":.54,"n":150}}}
    p.write_text(json.dumps(d))
    reg=CollectorRegistry(); reg.register(ModelCollector(p))
    body=generate_latest(reg).decode()
    assert 'model_f1_score{scenario="combined_drift"} 0.54' in body
    assert "model_f1_threshold 0.65" in body
