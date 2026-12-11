#!/bin/bash
# EC2 user data (GPU; launch with infra/launch_gpu.sh): gust-risk warnings for an
# already-scored model. Predicts the tuning slice (Jul-Sep 2024), tunes the CSI-best
# cutoffs (scripts/tune_nn_risk.py), adds risk_gust to the model's validation-year
# forecasts, rescores with it ("nnrisk") into a model-specific scorecard, emails, shuts down.
MODEL=seed2
TUNE_MONTHS="2024-07 2024-08 2024-09"
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-risk.log
NN_OUT=nn_${MODEL}_2024-10_2025-09.csv.gz
TUNE_OUT=tune_${MODEL}_2024-07_2024-09.csv.gz
CARD=validation_2024-10_2025-09_${MODEL}

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +120 || true   # hard backstop: 2 hours
finish() {
  rc=$?
  aws s3 cp "$LOG" "s3://$BUCKET/scores/baselines/logs/risk_${MODEL}_$(date -u +%Y-%m-%dT%H%M).log" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "Gust-risk tuning for $MODEL $status on $(hostname) at $(date -u)."; echo
    echo "Cutoffs: s3://$BUCKET/models/$MODEL/risk_cutoffs.json"
    echo "Scorecard: s3://$BUCKET/scores/baselines/$CARD.txt"; echo
    grep -E "tuned on|wrote|Error" "$LOG" | tail -n 10 || true
    echo; echo "Last lines:"; tail -n 8 "$LOG"; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: gust risk $MODEL $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
nvidia-smi
DEV=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/{print $1; exit}')
mkdir -p /data
if [ -n "$DEV" ]; then mkfs.xfs -f "$DEV" && mount "$DEV" /data; fi
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws configure set default.s3.max_concurrent_requests 64
for m in $TUNE_MONTHS; do
  aws s3 sync "s3://$BUCKET/zarr/$m.zarr/" "/data/zarr/$m.zarr/" --only-show-errors
  aws s3 sync "s3://$BUCKET/zarr/hrrrf/$m.zarr/" "/data/zarr/hrrrf/$m.zarr/" --only-show-errors
done
aws s3 sync "s3://$BUCKET/models/$MODEL/" /data/model/ --only-show-errors
mkdir -p data/baselines/nn
aws s3 cp "s3://$BUCKET/raw/baselines/nn/$NN_OUT" "data/baselines/nn/$NN_OUT" --only-show-errors

mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$mib" -ge 40000 ]; then BATCH=32; else BATCH=16; fi
uv run --python 3.12 --with torch --with metnet3-pytorch --with zarr --with numcodecs --with pandas --with numpy --with pyproj \
  python scripts/predict_nn.py /data/model/best.pt /data/model/stats.json /data/zarr --months 2024-07:2024-09 \
  --out "data/baselines/nn/$TUNE_OUT" --batch "$BATCH" --workers $(( $(nproc) - 2 )) --bf16
uv run --python 3.12 --with pandas --with numpy python scripts/tune_nn_risk.py "data/baselines/nn/$TUNE_OUT" \
  --out data/baselines/nn/risk_cutoffs.json --apply "data/baselines/nn/$NN_OUT"
aws s3 cp "data/baselines/nn/$TUNE_OUT" "s3://$BUCKET/raw/baselines/nn/$TUNE_OUT" --only-show-errors
aws s3 cp data/baselines/nn/risk_cutoffs.json "s3://$BUCKET/models/$MODEL/risk_cutoffs.json" --only-show-errors
aws s3 cp "data/baselines/nn/$NN_OUT" "s3://$BUCKET/raw/baselines/nn/$NN_OUT" --only-show-errors

aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "*" --include "*_2022-10_2026-10.csv" --only-show-errors
aws s3 sync "s3://$BUCKET/raw/baselines/" data/baselines/ --exclude "hrrr_extra/*" --exclude "nn/*" \
  --exclude "point_model/v*/*" --exclude "*/logs/*" --only-show-errors
NN_FILE="data/baselines/nn/$NN_OUT" uv run --python 3.12 --with pandas --with numpy --with pyproj \
  python scripts/score_baselines.py | tee data/baselines/scorecard.txt
aws s3 cp data/baselines/scores.csv "s3://$BUCKET/scores/baselines/$CARD.csv" --only-show-errors
aws s3 cp data/baselines/scorecard.txt "s3://$BUCKET/scores/baselines/$CARD.txt" --only-show-errors
