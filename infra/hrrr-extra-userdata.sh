#!/bin/bash
# EC2 user data: extract the extra HRRR gust fields (extract_hrrr_points.py --extra)
# at the output-box stations for Oct 2022 - Sep 2025 (train + validation years),
# upload to S3, email the result via SNS, then shut down.
# Launch with --instance-initiated-shutdown-behavior terminate.
# hrrrzarr is in us-west-1; reading it from us-east-1 is slower but fine.
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
DEST=s3://$BUCKET/raw/baselines/hrrr_extra/
LOG=/var/log/cavu-hrrr-extra.log
LOGKEY=raw/baselines/hrrr_extra/logs/extract_$(date -u +%Y-%m-%dT%H%M).log

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +420 || true   # hard backstop: 7 hours, whatever happens
finish() {
  rc=$?
  kill "${SYNC_PID:-0}" 2>/dev/null || true
  aws s3 sync /opt/cavu/out/ "$DEST" --only-show-errors || true
  aws s3 cp "$LOG" "s3://$BUCKET/$LOGKEY" || true
  n=$(ls /opt/cavu/out/hrrr_extra_*.csv.gz 2>/dev/null | wc -l)
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "HRRR extra-fields job $status on $(hostname) at $(date -u)."; echo
    echo "$n of 37 monthly files in $DEST"
    echo "Log: s3://$BUCKET/$LOGKEY"; echo
    echo "Per-month lines:"; grep -E "INFO 20[0-9]{2}-[0-9]{2}: " "$LOG" | tail -n 40 || true
    echo; echo "Last lines of the log:"; tail -n 20 "$LOG"; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: HRRR extra fields $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

mkdir -p /opt/cavu/out && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws s3 sync "$DEST" out/ --exclude "logs/*" --only-show-errors   # resume: finished months are skipped

# Upload finished months every 10 min, so a crash keeps what's done.
( while sleep 600; do aws s3 sync out/ "$DEST" --only-show-errors || true; done ) &
SYNC_PID=$!

uv run --python 3.12 --with zarr --with numcodecs --with s3fs --with numpy --with pandas --with pyproj \
  python -c "import zarr, s3fs" # warm the environment once before the parallel runs
run() {
  uv run --python 3.12 --with zarr --with numcodecs --with s3fs --with numpy --with pandas --with pyproj \
    python scripts/extract_hrrr_points.py "$1" "$2" out --extra --threads 32
}
# One process per year, in parallel.
run 2022-10-01 2023-10-01 & p1=$!
run 2023-10-01T01 2024-10-01 & p2=$!   # T01: first run 00Z, so years never write the same month
run 2024-10-01T01 2025-10-01 & p3=$!
wait $p1 && wait $p2 && wait $p3
