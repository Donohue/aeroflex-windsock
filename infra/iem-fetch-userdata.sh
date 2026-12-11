#!/bin/bash
# EC2 user data (small instance): fetch IEM ASOS histories for the crop stations,
# one month at a time (scripts/fetch_iem_batch.py: 40 stations per request, 10 s
# pauses), upload each finished month to raw/iem/ and mark it raw/iem/_done/YYYY-MM
# so the backfill builders waiting on it can start. Months already marked are
# skipped. Emails a summary via SNS, then shuts down.
MONTHS="__MONTHS__"
BUCKET=cavu-wx-rgz2b4
TOPIC=arn:aws:sns:us-east-1:630588206808:cavu-jobs
LOG=/var/log/cavu-iem.log
exec > >(tee -a "$LOG") 2>&1
set -uxo pipefail
shutdown -h +300 || true
DONE=""; FAILED=""
finish() {
  aws s3 cp "$LOG" "s3://$BUCKET/raw/iem/_logs/iem-fetch-$(date -u +%Y-%m-%dT%H%M).log" || true
  if [ -z "$FAILED" ]; then status=SUCCEEDED; else status="FAILED ($FAILED)"; fi
  printf 'IEM fetch %s at %s.\n\nFetched: %s\nFailed: %s\n' "$status" "$(date -u)" "${DONE:-none}" "${FAILED:-none}" > /tmp/msg.txt
  aws sns publish --region us-east-1 --topic-arn "$TOPIC" --subject "cavu: IEM fetch $status" --message file:///tmp/msg.txt || true
  shutdown -h now
}
trap finish EXIT
export AWS_DEFAULT_REGION=us-east-1 HOME=/root
dnf install -y -q tar gzip
mkdir -p /opt/cavu && cd /opt/cavu
aws s3 cp "s3://$BUCKET/code/cavu.tar.gz" - | tar xz
for m in $MONTHS; do
  aws s3 ls "s3://$BUCKET/raw/iem/_done/$m" >/dev/null 2>&1 && continue
  y=${m%-*}; mo=$((10#${m#*-})); [ $mo -eq 12 ] && end="$((y + 1))-01-01" || end="$y-$(printf %02d $((mo + 1)))-01"
  ok=0
  for attempt in 1 2 3; do   # IEM errors are usually transient (2023-04 and 2024-03 failed once, then worked)
    rm -f data/raw/iem/*_${m}_*.csv
    if python3 scripts/fetch_iem_batch.py in_crop "$m-01" "$end"; then ok=1; break; fi
    sleep 120
  done
  if [ $ok -eq 1 ]; then
    n=$(ls data/raw/iem/*_${m}_*.csv | wc -l)
    aws s3 sync data/raw/iem/ "s3://$BUCKET/raw/iem/" --exclude "*" --include "*_${m}_*" --only-show-errors \
      && echo "$n stations" | aws s3 cp - "s3://$BUCKET/raw/iem/_done/$m" && DONE="$DONE $m"
  else
    FAILED="$FAILED $m"
  fi
done
