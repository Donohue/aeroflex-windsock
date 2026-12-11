#!/bin/bash
# Launch a GPU job (an EC2 user-data script) on the first instance AWS will give us.
#
# On-demand L40S (g6e) capacity is often refused with InsufficientInstanceCapacity
# in every zone (2026-11-17: about 20 refusals before one g6e.4xlarge in us-east-1a).
# This tries every g6e size in every zone, repeats every RETRY_MIN minutes for up to
# WAIT_MIN minutes, then falls back to the A10G (g5.2xlarge), which has launched
# first time. Failed attempts cost nothing. Spot is not tried: it has never worked
# on this account.
#
# The user-data script must end with a shutdown (instances are launched with
# --instance-initiated-shutdown-behavior terminate) and should size its batch from
# the GPU it lands on (see gpu_batch in infra/smoke-gpu-userdata.sh).
#
# Usage: infra/launch_gpu.sh <user-data.sh> <name-tag> [WAIT_MIN=60] [RETRY_MIN=5]
#        DRY_RUN=1 infra/launch_gpu.sh ...   # check permissions and parameters only
set -uo pipefail
USERDATA=${1:?user-data script}
NAME=${2:?name tag}
WAIT_MIN=${3:-60}
RETRY_MIN=${4:-5}
export AWS_PROFILE=${AWS_PROFILE:-personal} AWS_DEFAULT_REGION=us-east-1

AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id \
      --query Parameter.Value --output text)
SG=sg-0bafdcfdab20940e8
PREFERRED=${PREFERRED-"g6e.2xlarge g6e.4xlarge g6e.xlarge"}   # cheapest L40S first
FALLBACK=${FALLBACK-"g5.2xlarge"}       # FALLBACK= (empty) for none
subnet() {  # default-VPC subnet per zone (macOS bash 3.2 has no associative arrays)
  case $1 in
    us-east-1a) echo subnet-54790031 ;; us-east-1b) echo subnet-844bedae ;;
    us-east-1c) echo subnet-4e079638 ;; us-east-1d) echo subnet-3d77df65 ;;
  esac
}
ZONES="us-east-1a us-east-1b us-east-1c us-east-1d"   # 1e and 1f don't offer g6e

try() {  # try <type> <zone>: prints the instance id on success
  local out
  out=$(aws ec2 run-instances ${DRY_RUN:+--dry-run} --image-id "$AMI" --instance-type "$1" \
    --subnet-id "$(subnet "$2")" --security-group-ids "$SG" --iam-instance-profile Name=wx-compute \
    --instance-initiated-shutdown-behavior terminate --user-data "file://$USERDATA" \
    --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=200,VolumeType=gp3,DeleteOnTermination=true}' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
    --query 'Instances[0].InstanceId' --output text 2>&1)
  if [[ $out == i-* ]]; then echo "$out"; return 0; fi
  if [[ $out == *DryRunOperation* ]]; then echo "dry-run-ok"; return 0; fi
  echo "  $1 $2: $(echo "$out" | grep -oE '\((InsufficientInstanceCapacity|Unsupported|[A-Za-z]+)\)' | head -1)" >&2
  return 1
}

deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
round=1
while :; do
  echo "$(date +%H:%M) round $round: trying $PREFERRED in $ZONES" >&2
  for t in $PREFERRED; do
    for z in $ZONES; do
      if id=$(try "$t" "$z"); then echo "$(date +%H:%M) launched $t in $z: $id" >&2; echo "$id"; exit 0; fi
    done
  done
  [ "$(date +%s)" -ge "$deadline" ] && break
  round=$((round + 1)); sleep $(( RETRY_MIN * 60 ))
done

echo "$(date +%H:%M) no L40S after $WAIT_MIN min; falling back to $FALLBACK" >&2
for t in $FALLBACK; do
  for z in $ZONES; do
    if id=$(try "$t" "$z"); then echo "$(date +%H:%M) launched $t in $z: $id" >&2; echo "$id"; exit 0; fi
  done
done
echo "$(date +%H:%M) no GPU instance could be launched" >&2
exit 1
