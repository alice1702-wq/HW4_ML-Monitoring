"""Expose calculated snapshots; no fabricated metrics or embedded thresholds."""
import argparse, json, time
from pathlib import Path
from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import GaugeMetricFamily

class ModelCollector:
    def __init__(self,path):
        self.path=Path(path)
    def collect(self):
        d=json.loads(self.path.read_text(encoding="utf-8"))
        f=GaugeMetricFamily("model_f1_score","F1 for each evaluation scenario",labels=["scenario"])
        n=GaugeMetricFamily("model_window_size","Labeled observations",labels=["scenario"])
        for name,x in d["scenarios"].items():
            f.add_metric([name],x["f1"]); n.add_metric([name],x["n"])
        yield f
        yield n
        yield GaugeMetricFamily("model_f1_reference","Reference F1",value=d["reference_f1"])
        yield GaugeMetricFamily("model_f1_baseline","Clean current control F1",value=d["baseline_f1"])
        yield GaugeMetricFamily("model_f1_threshold","Allowed F1 threshold",value=d["threshold"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--metrics",type=Path,default=Path(__file__).resolve().parent/"reports/metrics/monitoring.json")
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8000)
    args=p.parse_args()
    r=CollectorRegistry(); r.register(ModelCollector(args.metrics))
    start_http_server(args.port,addr=args.host,registry=r)
    print(f"Serving metrics on {args.host}:{args.port}",flush=True)
    while True: time.sleep(3600)
