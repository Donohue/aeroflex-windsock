#!/bin/bash
# EC2 user data (c7i.xlarge, CPU only): test the live forecast job (scripts/live_forecast.py).
#  1. Parity: build the inputs for an archived hour from the live feeds and compare them
#     and the forecasts with the training store (should be identical).
#  2. Timing: forecast the current hour with 1, 2 and 4 torch threads (stand-ins for
#     instance sizes); the 4-thread run does all 36 leads (10 min .. 6 h).
# Outputs go to s3://cavu-wx-rgz2b4/live/test/<UTC stamp>/; emails a summary; shuts down.
# Launch: infra/launch_live_test.sh
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
MODEL=seed3
PARITY_ISSUE=2025-09-15T18:00
PARITY_STORE=s3://$BUCKET/zarr/2025-09.zarr
LOG=/var/log/cavu-live-test.log
STAMP=$(date -u +%Y%m%dT%H%M)
OUT=s3://$BUCKET/live/test/$STAMP

exec > >(tee -a "$LOG") 2>&1
set -uxo pipefail
shutdown -h +120 || true   # hard backstop: 2 hours
STATUS=FAILED
finish() {
  aws s3 cp "$LOG" "$OUT/live-test.log" || true
  aws s3 sync /tmp/live "$OUT/" --exclude "*/stores/*" --only-show-errors || true
  { echo "Live forecast test $STATUS on $(hostname) ($(nproc) vCPU) at $(date -u). Outputs: $OUT/"; echo
    for f in /tmp/live/*/run_*.json; do
      [ -f "$f" ] || continue
      echo "== $f"
      python3 - "$f" <<'PY' || true
import json, sys
r = json.load(open(sys.argv[1]))
print(f"issue {r['issue']}  threads {r['torch_threads']}  leads {r['leads']}  stations reporting {r['stations_reporting']}")
print("timing (s):", r["timing_s"])
print("missing:", r["missing"] or "none")
if "parity" in r:
    p = r["parity"]
    print("parity max |diff| inputs:", {k: v["max_abs"] for k, v in p["inputs"].items()})
    print("parity max |diff| forecasts:", p["forecast_max_abs_diff"])
PY
      echo
    done
    grep -E "ERROR|Traceback|Error" "$LOG" | tail -n 20 || true; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: live forecast test $STATUS" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws s3 sync "s3://$BUCKET/models/$MODEL/" "models/$MODEL/" --only-show-errors
mkdir -p data/raw/hrrr
aws s3 cp "s3://$BUCKET/raw/hrrr/hrrr_20230115T00_static.grib2" data/raw/hrrr/ --only-show-errors
# CPU-only torch wheel (much smaller than the CUDA one)
UV="uv run --python 3.12 --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --with torch --with metnet3-pytorch --with zarr --with numcodecs --with s3fs --with boto3 --with netcdf4 \
  --with eccodes --with pyproj --with pandas --with numpy"
t0=$(date +%s)
$UV python -c "import torch, eccodes, netCDF4; print('env ok', torch.__version__)" || exit 1
echo "env setup: $(( $(date +%s) - t0 )) s"

set -e
$UV python scripts/live_forecast.py --model-dir "models/$MODEL" --issue "$PARITY_ISSUE" --leads hourly \
  --threads 4 --out /tmp/live/parity --compare "$PARITY_STORE"
for th in 1 2 4; do
  leads=hourly; [ $th -eq 4 ] && leads=all
  $UV python scripts/live_forecast.py --model-dir "models/$MODEL" --issue now --delay 15min --leads $leads \
    --threads $th --out /tmp/live/now-t$th
done
cp /tmp/live/now-t4/forecast.json /tmp/live/forecast.json
STATUS=SUCCEEDED
