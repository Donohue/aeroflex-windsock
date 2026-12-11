#!/bin/bash
# EC2 user data (c7i.4xlarge): build several months of training data, one after
# another, each to s3://cavu-wx-rgz2b4/zarr/YYYY-MM.zarr; skip months already built;
# email a summary via SNS; then shut down. Launch with
# --instance-initiated-shutdown-behavior terminate.
#
# MONTHS is filled in per instance by infra/launch_backfill.sh (e.g. "2022-10 2022-11").
# Station histories come from raw/iem/: the month's *_YYYY-MM_*.csv files for the
# crop stations (scripts/fetch_iem_batch.py) plus the long target-station files.
MONTHS="__MONTHS__"
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-backfill.log
GROUP=$(echo "$MONTHS" | awk '{print $1 "_to_" $NF}')

exec > >(tee -a "$LOG") 2>&1
set -uxo pipefail
shutdown -h +420 || true   # hard backstop: 7 hours (each month takes ~23 min; may wait for IEM files)
DONE=""; FAILED=""; SKIPPED=""
finish() {
  aws s3 cp "$LOG" "s3://$BUCKET/zarr/logs/backfill-$GROUP.log" || true
  if [ -z "$FAILED" ]; then status=SUCCEEDED; else status="FAILED ($FAILED)"; fi
  { echo "Backfill $GROUP $status on $(hostname) at $(date -u)."; echo
    echo "Built:   ${DONE:-none}"; echo "Skipped (already in S3): ${SKIPPED:-none}"; echo "Failed:  ${FAILED:-none}"; echo
    echo "Per-month lines:"; grep -E "INFO (elapsed|goes|mrms|hrrr|stations|failed)|ERROR" "$LOG" | tail -n 40 || true; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: backfill $GROUP $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws s3 sync "s3://$BUCKET/raw/hrrr/" data/raw/hrrr/ --only-show-errors
UV="uv run --python 3.12 --with zarr --with numcodecs --with s3fs --with boto3 --with netcdf4 --with eccodes --with pyproj --with pandas --with numpy"

for m in $MONTHS; do
  if aws s3 ls "s3://$BUCKET/zarr/$m.zarr/.zmetadata" >/dev/null 2>&1; then SKIPPED="$SKIPPED $m"; continue; fi
  y=${m%-*}; mo=$((10#${m#*-})); [ $mo -eq 12 ] && end="$((y + 1))-01-01" || end="$y-$(printf %02d $((mo + 1)))-01"
  # Wait for the month's station files: raw/iem/_done/YYYY-MM is written once all
  # crop stations are uploaded (by infra/iem-fetch-userdata.sh or by hand).
  waited=0
  until aws s3 ls "s3://$BUCKET/raw/iem/_done/$m" >/dev/null 2>&1; do
    [ $waited -ge 240 ] && break
    sleep 60; waited=$((waited + 1))
  done
  rm -rf data/raw/iem && mkdir -p data/raw/iem
  aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "*" --include "*_${m}_*" --include "*_2022-10_2026-10.csv" --only-show-errors
  n=$(ls data/raw/iem/*_${m}_*.csv 2>/dev/null | wc -l)
  echo "=== $m: $n month station files $(date -u)"
  if [ "$n" -lt 700 ]; then echo "only $n station files for $m"; FAILED="$FAILED $m"; continue; fi
  if $UV python scripts/build_month.py "$m-01" "$end" "s3://$BUCKET/zarr/$m.zarr" --workers 14; then
    DONE="$DONE $m"
  else
    FAILED="$FAILED $m"
  fi
done
