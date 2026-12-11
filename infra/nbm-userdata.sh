#!/bin/bash
# EC2 user data: extract NBM station guidance for the validation year, rescore
# all baselines, upload everything to S3, email the result via SNS, then shut down.
# Launch with --instance-initiated-shutdown-behavior terminate, so shutting down
# terminates the instance and billing stops.
START=2024-09-30      # a day early, so the first issues have a published run
END=2025-10-01
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-nbm.log
LOGKEY=scores/baselines/logs/nbm_$(date -u +%Y-%m-%dT%H%M).log

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +150 || true   # hard backstop: 2.5 hours, whatever happens
finish() {
  rc=$?
  aws s3 cp "$LOG" "s3://$BUCKET/$LOGKEY" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "NBM baseline job $status on $(hostname) at $(date -u)."; echo
    echo "Log: s3://$BUCKET/$LOGKEY"
    echo "NBM extract: s3://$BUCKET/raw/baselines/nbm/"
    echo "Scorecard: s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt"; echo
    echo "Last lines of the log:"; tail -n 40 "$LOG"; } > /tmp/msg.txt
  aws sns publish --topic-arn "$TOPIC" --subject "cavu: NBM baseline $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz

# 1. Extract NBM (about 250 GB read from the public bucket in-region, ~3 MB/month kept)
uv run --python 3.12 --with boto3 --with pandas \
  python scripts/extract_nbm.py "$START" "$END" data/baselines/nbm 64
aws s3 sync data/baselines/nbm/ "s3://$BUCKET/raw/baselines/nbm/" --only-show-errors

# 2. Rescore every baseline with NBM included
aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "networks/*" --exclude "*_2023-01_2023-02.csv" --only-show-errors
aws s3 sync "s3://$BUCKET/raw/baselines/" data/baselines/ --exclude "nbm/*" --only-show-errors
uv run --python 3.12 --with pandas --with numpy --with pyproj \
  python scripts/score_baselines.py | tee data/baselines/scorecard.txt
aws s3 cp data/baselines/scores.csv "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.csv" --only-show-errors
aws s3 cp data/baselines/scorecard.txt "s3://$BUCKET/scores/baselines/validation_2024-10_2025-09.txt" --only-show-errors
