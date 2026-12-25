"""Classification quality and group fairness metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

def ratio(n, d):
    return float(n / d) if d else np.nan

def quality(frame):
    y, p = frame.survived, frame.prediction
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y,p,labels=[0,1]).ravel())
    return dict(n=len(frame), positive_n=tp+fn, positive_rate=ratio(tp+fn,len(frame)),
                predicted_positive_rate=ratio(tp+fp,len(frame)), accuracy=ratio(tp+tn,len(frame)),
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), roc_auc=roc_auc_score(y,frame.score) if y.nunique()==2 else np.nan,
                tn=tn, fp=fp, fn=fn, tp=tp)

def fairness(frame):
    rows=[]
    for sex, g in frame.groupby("sex", observed=True):
        q=quality(g)
        rows.append(dict(sex=sex,n=q["n"],actual_positive_n=q["positive_n"],
            predicted_positive_n=q["tp"]+q["fp"], actual_positive_rate=q["positive_rate"],
            selection_rate=q["predicted_positive_rate"], precision=q["precision"], TPR=q["recall"],
            FPR=ratio(q["fp"], q["fp"]+q["tn"]), F1=q["f1"],
            small_group=q["n"]<30, small_positive=q["positive_n"]<10,
            small_negative=q["n"]-q["positive_n"]<10))
    groups=pd.DataFrame(rows).set_index("sex")
    f,m=groups.loc["female"],groups.loc["male"]
    return groups, dict(DI_min_max=ratio(min(f.selection_rate,m.selection_rate),max(f.selection_rate,m.selection_rate)),
        DPD_female_minus_male=f.selection_rate-m.selection_rate, EOD_female_minus_male=f.TPR-m.TPR)
