"""Check real Prometheus target, series, and active alert states; save proof."""
import argparse
import json
import time
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parent
def verify(url,exporter,metrics,output,timeout):
    session=requests.Session()
    session.trust_env=False # loopback traffic should not use external proxy
    d=json.loads(metrics.read_text(encoding="utf-8"))
    expected={name:x["f1"] for name,x in d["scenarios"].items()}
    firing={name for name,x in expected.items() if x<d["threshold"]}
    deadline=time.monotonic()+timeout
    error=None
    def get(path,params=None):
        resp=session.get(url+path,params=params,timeout=5); resp.raise_for_status()
        data=resp.json()
        assert data["status"]=="success",data
        return data
    while time.monotonic()<deadline:
        try:
            exposition=session.get(exporter+"/metrics",timeout=5); exposition.raise_for_status()
            targets=get("/api/v1/targets")
            assert any(t["labels"]["job"]=="ml_model" and t["health"]=="up" for t in targets["data"]["activeTargets"])
            values=get("/api/v1/query",{"query":"model_f1_score"})
            actual={r["metric"]["scenario"]:float(r["value"][1]) for r in values["data"]["result"]}
            assert actual.keys()==expected.keys() and all(abs(v-expected[k])<1e-10 for k,v in actual.items()),(actual,expected)
            threshold=get("/api/v1/query",{"query":"model_f1_threshold"})
            assert abs(float(threshold["data"]["result"][0]["value"][1])-d["threshold"])<1e-10
            alerts=get("/api/v1/alerts")
            active=[a for a in alerts["data"]["alerts"] if a["labels"]["alertname"]=="LowModelF1"]
            seen={a["labels"]["scenario"] for a in active if a["state"]=="firing"}
            assert seen==firing,(seen,firing)
            assert all(a["state"]=="firing" for a in active)
            result=dict(expected=expected,expected_firing=sorted(firing),targets=targets,query=values,threshold=threshold,alerts=alerts,exporter_metrics=exposition.text,checked_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_text(json.dumps(result,indent=2),encoding="utf-8")
            print("Verified: target UP, F1 series, threshold, firing",sorted(seen))
            return result
        except (requests.RequestException,AssertionError,IndexError,KeyError) as e:
            error=e; time.sleep(3)
    raise RuntimeError(f"Prometheus checks did not pass within {timeout}s: {error}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:9090")
    p.add_argument("--exporter",default="http://127.0.0.1:8000")
    p.add_argument("--metrics",type=Path,default=ROOT/"reports/metrics/monitoring.json")
    p.add_argument("--output",type=Path,default=ROOT/"reports/metrics/prometheus_evidence.json")
    p.add_argument("--timeout",type=int,default=120)
    a=p.parse_args(); verify(a.url,a.exporter,a.metrics,a.output,a.timeout)
