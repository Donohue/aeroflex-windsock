#!/bin/bash
# EC2 user data: train the point model (scripts/point_model.py) on the train years,
# predict the validation year, rescore all baselines, upload everything, email the
# result via SNS, then shut down. Launch with
# --instance-initiated-shutdown-behavior terminate.
# Edit TAG before launching; forecasts are also kept under point_model/$TAG/.
TAG=v3
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-point.log
LOGKEY=scores/baselines/logs/point_model_${TAG}_$(date -u +%Y-%m-%dT%H%M).log

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +300 || true   # hard backstop: 5 hours, whatever happens
finish() {
  rc=$?
  aws s3 cp "$LOG" "s3://$BUCKET/$LOGKEY" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "Point model $TAG job $status on $(hostname) at $(date -u)."; echo
    echo "Log: s3://$BUCKET/$LOGKEY"
    echo "Forecasts: s3://$BUCKET/raw/baselines/point_model/$TAG/"
    echo "Scorecard: s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt"; echo
    echo "Training lines:"; grep -E "INFO (loaded|train |HRRR extra|gust-risk)|rounds \(early|wrote" "$LOG" || true
    echo; echo "Last lines of the log:"; tail -n 20 "$LOG"; } > /tmp/msg.txt
  aws sns publish --topic-arn "$TOPIC" --subject "cavu: point model $TAG $status" --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "networks/*" --exclude "*_2023-01_2023-02.csv" --only-show-errors
aws s3 sync "s3://$BUCKET/raw/baselines/" data/baselines/ --exclude "point_model/*" --exclude "*/logs/*" --only-show-errors

uv run --python 3.12 --with pandas --with numpy --with pyproj --with scikit-learn python scripts/point_model.py
F=data/baselines/point_model/point_2024-10_2025-09.csv.gz
aws s3 cp "$F" "s3://$BUCKET/raw/baselines/point_model/$TAG/" --only-show-errors
aws s3 cp "$F" "s3://$BUCKET/raw/baselines/point_model/" --only-show-errors   # current version

uv run --python 3.12 --with pandas --with numpy --with pyproj \
  python scripts/score_baselines.py | tee data/baselines/scorecard.txt
aws s3 cp data/baselines/scores.csv "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.csv" --only-show-errors
aws s3 cp data/baselines/scorecard.txt "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt" --only-show-errors
