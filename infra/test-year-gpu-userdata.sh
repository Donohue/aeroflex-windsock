#!/bin/bash
# EC2 user data (GPU; infra/launch_gpu.sh): run a chosen model over the sealed TEST year
# (Oct 2025 - Sep 2026) once, with its frozen gust-risk cutoffs (models/$MODEL/risk_cutoffs.json,
# tuned on Jul-Sep 2024; nothing is tuned here). Writes raw/baselines/nn/test/nn_$MODEL_2025-10_2026-09.csv.gz.
# Scoring runs afterwards with SCORE_PERIOD=test (cheap; the Mac is fine). Emails via SNS, shuts down.
# Launch when zarr/ and zarr/hrrrf/ hold all 12 test months:
#   PREFERRED="g6e.2xlarge g6e.4xlarge" infra/launch_gpu.sh infra/test-year-gpu-userdata.sh cavu-test-seed3 120
MODEL=seed3
MONTHS="2025-10 2025-11 2025-12 2026-01 2026-02 2026-03 2026-04 2026-05 2026-06 2026-07 2026-08 2026-09"
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-test-predict.log
OUT=nn_${MODEL}_2025-10_2026-09.csv.gz

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +240 || true   # hard backstop: 4 hours
finish() {
  rc=$?
  aws s3 cp "$LOG" "s3://$BUCKET/scores/baselines/logs/test_predict_${MODEL}_$(date -u +%Y-%m-%dT%H%M).log" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "Test-year forecasts of $MODEL $status on $(hostname) at $(date -u)."; echo
    echo "Forecasts: s3://$BUCKET/raw/baselines/nn/test/$OUT"; echo
    grep -E "INFO (loaded|[0-9]+ stores|wrote)|Error" "$LOG" | tail -n 10 || true
    echo; echo "Last lines:"; tail -n 8 "$LOG"; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: test-year forecasts $MODEL $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
for m in $MONTHS; do
  aws s3 ls "s3://$BUCKET/zarr/$m.zarr/.zmetadata" >/dev/null
  aws s3 ls "s3://$BUCKET/zarr/hrrrf/$m.zarr/.zmetadata" >/dev/null
done

nvidia-smi
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$([ "$GPU_MB" -ge 40000 ] && echo 32 || echo 16)
DEV=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/{print $1; exit}')
mkdir -p /data
if [ -n "$DEV" ]; then mkfs.xfs -f "$DEV" && mount "$DEV" /data; fi
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws configure set default.s3.max_concurrent_requests 64
for m in $MONTHS; do
  aws s3 sync "s3://$BUCKET/zarr/$m.zarr/" "/data/zarr/$m.zarr/" --only-show-errors
  aws s3 sync "s3://$BUCKET/zarr/hrrrf/$m.zarr/" "/data/zarr/hrrrf/$m.zarr/" --only-show-errors
done
aws s3 sync "s3://$BUCKET/models/$MODEL/" /data/model/ --only-show-errors

UV="uv run --python 3.12 --with torch --with metnet3-pytorch --with zarr --with numcodecs --with pandas --with numpy --with pyproj"
mkdir -p data/baselines/nn
$UV python scripts/predict_nn.py /data/model/best.pt /data/model/stats.json /data/zarr --months 2025-10:2026-09 \
  --out "data/baselines/nn/$OUT" --batch "$BATCH" --workers $(( $(nproc) - 2 )) --bf16
uv run --python 3.12 --with pandas --with numpy python - <<PY
import json, pandas as pd, sys
sys.path.insert(0, "scripts")
from tune_nn_risk import risk_gust
q = pd.read_csv("data/baselines/nn/$OUT")
q["risk_gust"] = risk_gust(q, json.load(open("/data/model/risk_cutoffs.json")))
q.to_csv("data/baselines/nn/$OUT", index=False, float_format="%.3f")
PY
aws s3 cp "data/baselines/nn/$OUT" "s3://$BUCKET/raw/baselines/nn/test/$OUT" --only-show-errors
