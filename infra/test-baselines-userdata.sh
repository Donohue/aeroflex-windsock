#!/bin/bash
# EC2 user data (c7i.8xlarge): baselines for the sealed TEST year (Oct 2025 - Sep 2026),
# scored once for the model chosen for publication. Nothing here is fit or tuned on it.
#   1. in parallel: NBM (scripts/extract_nbm.py), HRRR at the stations and HRRR extra
#      fields (scripts/extract_hrrr_points.py), uploaded to raw/baselines/
#   2. the point model (scripts/point_model.py), trained on the train years exactly as v3,
#      predicting the test year (POINT_EVAL=test) -> raw/baselines/point_model/point_2025-10_2026-09.csv.gz
# LAMP was fetched separately. Emails via SNS and shuts down.
# Launch: infra/launch_cpu.sh infra/test-baselines-userdata.sh cavu-test-baselines c7i.8xlarge 80
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-test-baselines.log
LOGKEY=scores/baselines/logs/test_baselines_$(date -u +%Y-%m-%dT%H%M).log

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +480 || true   # hard backstop: 8 hours
finish() {
  rc=$?
  aws s3 cp "$LOG" "s3://$BUCKET/$LOGKEY" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "Test-year baselines $status on $(hostname) at $(date -u)."; echo "Log: s3://$BUCKET/$LOGKEY"; echo
    for d in nbm hrrr_points hrrr_extra; do
      echo "$d test-year files: $(ls /opt/cavu/data/baselines/$d/*_2025-1[0-2].csv.gz /opt/cavu/data/baselines/$d/*_2026-*.csv.gz 2>/dev/null | wc -l)"
    done
    ls -la /opt/cavu/data/baselines/point_model/point_2025-10_2026-09.csv.gz 2>/dev/null || echo "no point-model test file"
    echo; grep -E "gust-risk cutoffs|wrote|ERROR|Error" "$LOG" | tail -n 15 || true
    echo; echo "Last lines:"; tail -n 15 "$LOG"; } > /tmp/msg.txt
  aws sns publish --topic-arn "$TOPIC" --subject "cavu: test-year baselines $status" --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
mkdir -p data/baselines/nbm data/baselines/hrrr_points data/baselines/hrrr_extra
UVX="uv run --python 3.12 --with zarr --with numcodecs --with s3fs --with numpy --with pandas --with pyproj"
$UVX python -c "import zarr, s3fs"   # warm the environment before the parallel runs

# 1. extractions, in parallel (HRRR from inits 2025-10-01 00Z: the validation files end at 2025-09-30 23Z)
uv run --python 3.12 --with boto3 --with pandas python scripts/extract_nbm.py 2025-10-01 2026-10-01 data/baselines/nbm 32 & p1=$!   # Sep 30 runs are in the validation file
$UVX python scripts/extract_hrrr_points.py 2025-10-01T01 2026-10-01 data/baselines/hrrr_points --threads 24 & p2=$!
$UVX python scripts/extract_hrrr_points.py 2025-10-01T01 2026-10-01 data/baselines/hrrr_extra --extra --threads 24 & p3=$!
wait $p1 && wait $p2 && wait $p3
for d in nbm hrrr_points hrrr_extra; do aws s3 sync "data/baselines/$d/" "s3://$BUCKET/raw/baselines/$d/" --only-show-errors; done

# 2. point model: train years (all HRRR files), predict the test year
aws s3 sync "s3://$BUCKET/raw/iem/" data/raw/iem/ --exclude "*" --include "*_2022-10_2026-10.csv" --only-show-errors
for d in hrrr_points hrrr_extra; do aws s3 sync "s3://$BUCKET/raw/baselines/$d/" "data/baselines/$d/" --exclude "logs/*" --only-show-errors; done
POINT_EVAL=test uv run --python 3.12 --with pandas --with numpy --with pyproj --with scikit-learn python scripts/point_model.py
aws s3 cp data/baselines/point_model/point_2025-10_2026-09.csv.gz "s3://$BUCKET/raw/baselines/point_model/test/" --only-show-errors
