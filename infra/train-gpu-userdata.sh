#!/bin/bash
# EC2 user data (GPU; launch with infra/launch_gpu.sh): train the seed model, then
# (PREDICT=1) score it on the validation year on the same instance.
#
#   1. Wait (up to WAIT_MIN) for the train months' stores (and HRRR forecast stores
#      with HRRRF=1), copy them to the instance-store NVMe.
#   2. scripts/train.py (base config, batch from GPU memory); upload the run
#      directory to S3 every 10 minutes and at the end.
#   3. PREDICT=1: predict the tuning slice (Jul-Sep 2024, already on disk) and tune
#      the gust-risk cutoffs (scripts/tune_nn_risk.py); swap the train months for
#      the validation year, run scripts/predict_nn.py with best.pt, add risk_gust,
#      rescore every baseline, upload.
#   4. Email a summary via SNS, shut down.
#
# Runs so far: seed1 (15k steps, no HRRR forecast, no dropout; RUN=seed1 STEPS=15000
# MAX_HOURS=4.5 HRRRF=0 DROPOUT=0 PREDICT=0), seed2 (STEPS=60000 MAX_HOURS=13 ANCHOR=0
# EVENT_WEIGHT=1 BOX_DROP=0 WEIGHT_DECAY=0.01) and seed3 (the settings below).
# Needs a 450 GB+ instance store: g6e.2xlarge or 4xlarge (not g6e.xlarge, 250 GB).
RUN=seed3
STEPS=25000
MAX_HOURS=7
HRRRF=1
DROPOUT=0.5
ANCHOR=1
EVENT_WEIGHT=3
BOX_DROP=0.1
WEIGHT_DECAY=0.05
SEED=0
PREDICT=1
WAIT_MIN=240
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
STAMP=$(date -u +%Y-%m-%dT%H%M)
DEST=s3://$BUCKET/checkpoints/$RUN-$STAMP
LOG=/var/log/cavu-train.log
TRAIN_MONTHS="2022-10 2022-11 2022-12 2023-01 2023-02 2023-03 2023-04 2023-05 2023-06 2023-07 2023-08 2023-09
 2023-10 2023-11 2023-12 2024-01 2024-02 2024-03 2024-04 2024-05 2024-06 2024-07 2024-08 2024-09"
VAL_MONTHS="2024-10 2024-11 2024-12 2025-01 2025-02 2025-03 2025-04 2025-05 2025-06 2025-07 2025-08 2025-09"
NN_OUT=nn_${RUN}_2024-10_2025-09.csv.gz
TUNE_OUT=tune_${RUN}_2024-07_2024-09.csv.gz

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +$(( (${MAX_HOURS%.*} + 5) * 60 )) || true   # hard backstop: training cap + 5 hours, whatever happens
STAGE=setup
finish() {
  rc=$?
  kill "${SYNC_PID:-0}" 2>/dev/null || true
  aws s3 sync /data/run/ "$DEST/" --only-show-errors || true
  aws s3 cp "$LOG" "$DEST/train.log" || true
  # Small files also go to scores/ (checkpoints/ expires after 30 days); the model to models/.
  for f in train_log.csv config.json; do aws s3 cp "/data/run/$f" "s3://$BUCKET/scores/train/$RUN-$STAMP/$f" || true; done
  aws s3 cp "$LOG" "s3://$BUCKET/scores/train/$RUN-$STAMP/train.log" || true
  for f in best.pt stats.json config.json; do aws s3 cp "/data/run/$f" "s3://$BUCKET/models/$RUN/$f" --only-show-errors || true; done
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc, stage $STAGE)"; fi
  { echo "Training $RUN $status on $(hostname) at $(date -u)."; echo
    echo "Model: s3://$BUCKET/models/$RUN/ (best.pt); run: $DEST/"; echo "Log and CSV: s3://$BUCKET/scores/train/$RUN-$STAMP/"
    [ "$PREDICT" = 1 ] && echo "Forecasts: s3://$BUCKET/raw/baselines/nn/$NN_OUT" && \
      echo "Scorecard: s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt"; echo
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    grep -E "INFO (model|[0-9]+ month)|new best|time limit|done:|wrote|Error|out of memory" "$LOG" | tail -n 30 || true
    echo; echo "Last lines:"; tail -n 8 "$LOG"; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: training $RUN $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
nvidia-smi
DEV=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/{print $1; exit}')
mkdir -p /data
if [ -n "$DEV" ]; then mkfs.xfs -f "$DEV" && mount "$DEV" /data; fi
df -h /data
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws configure set default.s3.max_concurrent_requests 64
UV="uv run --python 3.12 --with torch --with metnet3-pytorch --with zarr --with numcodecs --with pandas --with numpy --with pyproj"

wait_for() {  # wait_for <months>: every store (and HRRR forecast store) exists in S3
  for i in $(seq 1 "$WAIT_MIN"); do
    missing=0
    for m in $1; do
      aws s3 ls "s3://$BUCKET/zarr/$m.zarr/.zmetadata" >/dev/null 2>&1 || missing=$((missing + 1))
      [ "$HRRRF" = 1 ] && { aws s3 ls "s3://$BUCKET/zarr/hrrrf/$m.zarr/.zmetadata" >/dev/null 2>&1 || missing=$((missing + 1)); }
    done
    [ $missing -eq 0 ] && return 0
    echo "$(date -u +%H:%M) waiting for $missing stores"; sleep 60
  done
  return 1
}
fetch() {  # fetch <months>: copy the stores to /data/zarr
  t0=$(date +%s)
  for m in $1; do
    aws s3 sync "s3://$BUCKET/zarr/$m.zarr/" "/data/zarr/$m.zarr/" --only-show-errors
    [ "$HRRRF" = 1 ] && aws s3 sync "s3://$BUCKET/zarr/hrrrf/$m.zarr/" "/data/zarr/hrrrf/$m.zarr/" --only-show-errors
  done
  echo "data sync: $(( $(date +%s) - t0 )) s, $(du -sh /data/zarr | cut -f1)"; df -h /data
}

STAGE=wait; wait_for "$TRAIN_MONTHS"
STAGE=sync; fetch "$TRAIN_MONTHS"

mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$mib" -ge 40000 ]; then BATCH=8; else BATCH=4; fi   # base needs ~26 GB at batch 8
WORKERS=$(( $(nproc) - 2 ))
EXTRA=""
[ "$HRRRF" = 1 ] && EXTRA="$EXTRA --hrrrf"
[ "$DROPOUT" != 0 ] && EXTRA="$EXTRA --station-dropout $DROPOUT"
[ "$ANCHOR" = 1 ] && EXTRA="$EXTRA --anchor --event-weight $EVENT_WEIGHT"
[ "$BOX_DROP" != 0 ] && EXTRA="$EXTRA --box-drop $BOX_DROP"
EXTRA="$EXTRA --weight-decay $WEIGHT_DECAY --seed $SEED"
mkdir -p /data/run
( while sleep 600; do aws s3 sync /data/run/ "$DEST/" --exclude "*.pt" --only-show-errors || true; done ) &
SYNC_PID=$!

STAGE=train
$UV python scripts/train.py /data/zarr --size base --steps "$STEPS" --batch "$BATCH" --bf16 --workers "$WORKERS" \
  --eval-every 2000 --max-hours "$MAX_HOURS" --out /data/run $EXTRA
aws s3 cp /data/run/best.pt "$DEST/best.pt" --only-show-errors
for f in best.pt stats.json config.json; do aws s3 cp "/data/run/$f" "s3://$BUCKET/models/$RUN/$f" --only-show-errors; done

[ "$PREDICT" = 1 ] || exit 0
STAGE=tune
$UV python scripts/predict_nn.py /data/run/best.pt /data/run/stats.json /data/zarr --months 2024-07:2024-09 \
  --out "data/baselines/nn/$TUNE_OUT" --batch 32 --workers "$WORKERS" --bf16
uv run --python 3.12 --with pandas --with numpy python scripts/tune_nn_risk.py "data/baselines/nn/$TUNE_OUT" \
  --out /data/run/risk_cutoffs.json
aws s3 cp "data/baselines/nn/$TUNE_OUT" "s3://$BUCKET/raw/baselines/nn/$TUNE_OUT" --only-show-errors
aws s3 cp /data/run/risk_cutoffs.json "s3://$BUCKET/models/$RUN/risk_cutoffs.json" --only-show-errors

STAGE=predict
rm -rf /data/zarr
WAIT_MIN=60 wait_for "$VAL_MONTHS"
fetch "$VAL_MONTHS"
$UV python scripts/predict_nn.py /data/run/best.pt /data/run/stats.json /data/zarr --months 2024-10:2025-09 \
  --out "data/baselines/nn/$NN_OUT" --batch 32 --workers "$WORKERS" --bf16
uv run --python 3.12 --with pandas --with numpy python - <<PY
import json, pandas as pd, sys
sys.path.insert(0, "scripts")
from tune_nn_risk import risk_gust
q = pd.read_csv("data/baselines/nn/$NN_OUT")
q["risk_gust"] = risk_gust(q, json.load(open("/data/run/risk_cutoffs.json")))
q.to_csv("data/baselines/nn/$NN_OUT", index=False, float_format="%.3f")
PY
aws s3 cp "data/baselines/nn/$NN_OUT" "s3://$BUCKET/raw/baselines/nn/$NN_OUT" --only-show-errors

STAGE=score
aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "*" --include "*_2022-10_2026-10.csv" --only-show-errors
aws s3 sync "s3://$BUCKET/raw/baselines/" data/baselines/ --exclude "hrrr_extra/*" --exclude "nn/*" \
  --exclude "point_model/v*/*" --exclude "*/logs/*" --only-show-errors
NN_FILE="data/baselines/nn/$NN_OUT" uv run --python 3.12 --with pandas --with numpy --with pyproj \
  python scripts/score_baselines.py | tee data/baselines/scorecard.txt
aws s3 cp data/baselines/scores.csv "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.csv" --only-show-errors
aws s3 cp data/baselines/scorecard.txt "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt" --only-show-errors
