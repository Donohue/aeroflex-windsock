#!/bin/bash
# EC2 user data (c7i.4xlarge): build HRRR forecast companion stores
# (scripts/build_hrrrf.py) for several months, each to
# s3://cavu-wx-rgz2b4/zarr/hrrrf/YYYY-MM.zarr; skip months already built; email a
# summary via SNS; shut down. Launch with infra/launch_backfill.sh (USERDATA=this file).
# MONTHS is filled in per instance by the launcher.
MONTHS="__MONTHS__"
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-hrrrf.log
GROUP=$(echo "$MONTHS" | awk '{print $1 "_to_" $NF}')

exec > >(tee -a "$LOG") 2>&1
set -uxo pipefail
shutdown -h +360 || true   # hard backstop: 6 hours
DONE=""; FAILED=""; SKIPPED=""
finish() {
  aws s3 cp "$LOG" "s3://$BUCKET/zarr/logs/hrrrf-$GROUP.log" || true
  if [ -z "$FAILED" ]; then status=SUCCEEDED; else status="FAILED ($FAILED)"; fi
  { echo "HRRR forecast stores $GROUP $status on $(hostname) at $(date -u)."; echo
    echo "Built:   ${DONE:-none}"; echo "Skipped (already in S3): ${SKIPPED:-none}"; echo "Failed:  ${FAILED:-none}"; echo
    grep -E "INFO (elapsed|HRRR forecasts done)|WARNING|ERROR" "$LOG" | tail -n 40 || true; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: hrrrf $GROUP $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws configure set default.s3.max_concurrent_requests 32
UV="uv run --python 3.12 --with zarr --with numcodecs --with s3fs --with boto3 --with netcdf4 --with eccodes --with pyproj --with pandas --with numpy"

for m in $MONTHS; do
  if aws s3 ls "s3://$BUCKET/zarr/hrrrf/$m.zarr/.zmetadata" >/dev/null 2>&1; then SKIPPED="$SKIPPED $m"; continue; fi
  y=${m%-*}; mo=$((10#${m#*-})); [ $mo -eq 12 ] && end="$((y + 1))-01-01" || end="$y-$(printf %02d $((mo + 1)))-01"
  rm -rf /tmp/hrrrf
  if $UV python scripts/build_hrrrf.py "$m-01" "$end" "/tmp/hrrrf/$m.zarr" --workers 16 \
     && aws s3 sync "/tmp/hrrrf/$m.zarr/" "s3://$BUCKET/zarr/hrrrf/$m.zarr/" --only-show-errors; then
    DONE="$DONE $m"
  else
    FAILED="$FAILED $m"
  fi
done
