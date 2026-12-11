#!/bin/bash
# Launch the training-data backfill: split the months over N c7i.4xlarge instances
# (on-demand), each running infra/backfill-userdata.sh with its own month list.
# Months already in s3://cavu-wx-rgz2b4/zarr/ are skipped by the instances.
#
# USERDATA=infra/hrrrf-userdata.sh runs the HRRR forecast stores job instead (NAME tags it).
#
# Usage: infra/launch_backfill.sh N MONTH [MONTH ...]
#        DRY_RUN=1 infra/launch_backfill.sh 6 2022-10 2022-11 ...
set -euo pipefail
N=${1:?number of instances}; shift
export AWS_PROFILE=${AWS_PROFILE:-personal} AWS_DEFAULT_REGION=us-east-1
cd "$(dirname "$0")/.."
AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
      --query Parameter.Value --output text)
tmp=$(mktemp -d)
months=("$@")
USERDATA=${USERDATA:-infra/backfill-userdata.sh}
NAME=${NAME:-cavu-backfill}
for ((i = 0; i < N; i++)); do
  mine=""
  for ((k = i; k < ${#months[@]}; k += N)); do mine="$mine ${months[$k]}"; done
  mine=${mine# }
  [ -z "$mine" ] && continue
  sed "s/__MONTHS__/$mine/" "$USERDATA" > "$tmp/ud-$i.sh"
  id=$(aws ec2 run-instances ${DRY_RUN:+--dry-run} --image-id "$AMI" --instance-type c7i.4xlarge \
    --subnet-id subnet-54790031 --security-group-ids sg-0bafdcfdab20940e8 --iam-instance-profile Name=wx-compute \
    --instance-initiated-shutdown-behavior terminate --user-data "file://$tmp/ud-$i.sh" \
    --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=40,VolumeType=gp3,DeleteOnTermination=true}' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME-$i}]" \
    --query 'Instances[0].InstanceId' --output text 2>&1 || true)
  echo "instance $i [$mine]: $id"
done
rm -rf "$tmp"
