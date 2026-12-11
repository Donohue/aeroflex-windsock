#!/bin/bash
# EC2 user data: build one month of training data to S3, then shut down.
# The instance must be launched with --instance-initiated-shutdown-behavior terminate,
# so shutting down terminates it and billing stops.
#
# Edit MONTH_START / MONTH_END before launching.
MONTH_START=2023-01-01
MONTH_END=2023-02-01
TAG=${MONTH_START:0:7}
BUCKET=cavu-wx-rgz2b4
LOG=/var/log/cavu-build.log

exec > >(tee -a "$LOG") 2>&1
set -euxo pipefail
shutdown -h +300 || true   # hard backstop: 5 hours, whatever happens
trap 'aws s3 cp "$LOG" "s3://$BUCKET/zarr/logs/build-$TAG.log" || true; shutdown -h now' EXIT

export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
aws s3 sync "s3://$BUCKET/raw/" data/raw/ --exclude "iem/networks/*" --only-show-errors

uv run --python 3.12 \
  --with zarr --with numcodecs --with s3fs --with boto3 --with netcdf4 --with eccodes \
  --with pyproj --with pandas --with numpy \
  python scripts/build_month.py "$MONTH_START" "$MONTH_END" "s3://$BUCKET/zarr/$TAG.zarr" --workers 14
