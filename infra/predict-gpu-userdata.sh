#!/bin/bash
# EC2 user data (GPU; launch with infra/launch_gpu.sh): run a trained model over the
# validation year (scripts/predict_nn.py), then rescore every baseline with it
# (scripts/score_baselines.py), upload, email via SNS, shut down.
# Waits up to 2 h for all validation-year month stores to exist first.
MODEL=seed1
MONTHS="2024-10 2024-11 2024-12 2025-01 2025-02 2025-03 2025-04 2025-05 2025-06 2025-07 2025-08 2025-09"
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-predict.log
OUT=nn_${MODEL}_2024-10_2025-09.csv.gz

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +240 || true   # hard backstop: 4 hours
finish() {
  rc=$?
  aws s3 cp "$LOG" "s3://$BUCKET/scores/baselines/logs/predict_${MODEL}_$(date -u +%Y-%m-%dT%H%M).log" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "Validation-year scoring of $MODEL $status on $(hostname) at $(date -u)."; echo
    echo "Forecasts: s3://$BUCKET/raw/baselines/nn/$OUT"
    echo "Scorecard: s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt"; echo
    grep -E "INFO (loaded|[0-9]+ stores|wrote)|\+nn:|Error" "$LOG" | tail -n 20 || true
    echo; echo "Last lines:"; tail -n 8 "$LOG"; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: scoring $MODEL $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
for i in $(seq 1 120); do
  missing=0
  for m in $MONTHS; do aws s3 ls "s3://$BUCKET/zarr/$m.zarr/.zmetadata" >/dev/null 2>&1 || missing=$((missing + 1)); done
  [ $missing -eq 0 ] && break
  echo "waiting for $missing validation month stores"; sleep 60
done
[ $missing -eq 0 ]

nvidia-smi
DEV=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/{print $1; exit}')
mkdir -p /data
if [ -n "$DEV" ]; then mkfs.xfs -f "$DEV" && mount "$DEV" /data; fi
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws configure set default.s3.max_concurrent_requests 64
for m in $MONTHS; do aws s3 sync "s3://$BUCKET/zarr/$m.zarr/" "/data/zarr/$m.zarr/" --only-show-errors; done
aws s3 sync "s3://$BUCKET/models/$MODEL/" /data/model/ --only-show-errors

UV="uv run --python 3.12 --with torch --with metnet3-pytorch --with zarr --with numcodecs --with pandas --with numpy --with pyproj"
$UV python scripts/predict_nn.py /data/model/best.pt /data/model/stats.json /data/zarr --months 2024-10:2025-09 \
  --out "data/baselines/nn/$OUT" --batch 32 --workers $(( $(nproc) - 2 )) --bf16
aws s3 cp "data/baselines/nn/$OUT" "s3://$BUCKET/raw/baselines/nn/$OUT" --only-show-errors

# Rescore everything with the neural model included
aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "*" --include "*_2022-10_2026-10.csv" --only-show-errors
aws s3 sync "s3://$BUCKET/raw/baselines/" data/baselines/ --exclude "hrrr_extra/*" --exclude "nn/*" \
  --exclude "point_model/v*/*" --exclude "*/logs/*" --only-show-errors
NN_FILE="data/baselines/nn/$OUT" uv run --python 3.12 --with pandas --with numpy --with pyproj \
  python scripts/score_baselines.py | tee data/baselines/scorecard.txt
aws s3 cp data/baselines/scores.csv "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.csv" --only-show-errors
aws s3 cp data/baselines/scorecard.txt "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt" --only-show-errors
