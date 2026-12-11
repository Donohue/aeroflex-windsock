#!/bin/bash
# EC2 user data (g6e.2xlarge, 1x L40S): Step 6 GPU smoke test. Trains the small,
# medium and base (34.5M) metnet3 configs on zarr/2023-01.zarr for a fixed time
# each, uploads the loss/timing CSVs, emails the summary via SNS, then shuts down.
# Launch with --instance-initiated-shutdown-behavior terminate, on the Deep Learning
# Base OSS Nvidia Driver GPU AMI (Amazon Linux 2023).
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
RUN=$(date -u +%Y-%m-%dT%H%M)
DEST=s3://$BUCKET/scores/smoke/$RUN
LOG=/var/log/cavu-smoke.log
# size:minutes:batch (batch "auto" = gpu_batch below)
PLAN="small:5:8 medium:8:8 base:15:auto"

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +75 || true   # hard backstop: 75 minutes, whatever happens
finish() {
  rc=$?
  aws s3 sync /opt/cavu/data/smoke/ "$DEST/" --exclude "*.pt" --only-show-errors || true
  aws s3 cp "$LOG" "$DEST/smoke.log" || true
  if [ $rc -eq 0 ]; then status=SUCCEEDED; else status="FAILED (exit $rc)"; fi
  { echo "GPU smoke test $status on $(hostname) at $(date -u)."; echo
    echo "Results: $DEST/"; echo
    nvidia-smi --query-gpu=name,memory.total --format=csv || true; echo
    grep -E "INFO (model|store)|done:|time limit|out of memory|Error" "$LOG" || true
    echo; echo "Last lines of the log:"; tail -n 15 "$LOG"; } > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: GPU smoke test $status" \
    --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
nvidia-smi
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws s3 sync "s3://$BUCKET/zarr/2023-01.zarr/" data/zarr/2023-01.zarr/ --only-show-errors

UV="uv run --python 3.12 --with torch --with metnet3-pytorch --with zarr --with numcodecs --with pandas --with numpy --with pyproj"
$UV python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Batch from GPU memory: base (34.5M) needs ~26 GB at batch 8 (L40S 48 GB fits;
# the A10G's 24 GB does not, so it gets batch 4).
gpu_batch() {
  local mib; mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  if [ "$mib" -ge 40000 ]; then echo 8; else echo 4; fi
}
for p in $PLAN; do
  IFS=: read -r size mins batch <<< "$p"
  [ "$batch" = auto ] && batch=$(gpu_batch)
  # A size that runs out of memory is logged and skipped; the others still run.
  $UV python scripts/smoke_train.py data/zarr/2023-01.zarr --size "$size" --batch "$batch" --bf16 \
    --workers 6 --steps 100000 --max-minutes "$mins" --eval-every 250 --log-every 25 || echo "size $size failed"
done
