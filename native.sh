#!/usr/bin/env bash
# Real local Prometheus fallback when Docker is unavailable.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
exporter_pid=""
prom_pid=""
cleanup() {
  [[ -z "$exporter_pid" ]] || kill "$exporter_pid" 2>/dev/null || true
  [[ -z "$prom_pid" ]] || kill "$prom_pid" 2>/dev/null || true
  rm -rf "$work"
}
trap cleanup EXIT
mkdir -p reports/metrics
sed 's/exporter:8000/127.0.0.1:18000/' prometheus.yml > "$work/prometheus.yml"
cp rules.yml "$work/rules.yml"
{ promtool --version; promtool check config "$work/prometheus.yml"; promtool test rules rules_test.yml; } > reports/metrics/promtool.log 2>&1
python exporter.py --port 18000 > "$work/exporter.log" 2>&1 &
exporter_pid=$!
prometheus --config.file="$work/prometheus.yml" --storage.tsdb.path="$work/db" --web.listen-address=127.0.0.1:19090 > "$work/prometheus.log" 2>&1 &
prom_pid=$!
python verify.py --url http://127.0.0.1:19090 --exporter http://127.0.0.1:18000
