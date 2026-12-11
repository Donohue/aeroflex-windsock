#!/bin/bash
# Launch one on-demand CPU instance running a user-data job (terminates itself when done).
# Usage: infra/launch_cpu.sh <user-data file> <name> [instance type, default c7i.xlarge] [disk GB, default 40]
#        (DRY_RUN=1 to check permissions)
set -euo pipefail
UD=${1:?user-data file}; NAME=${2:?name}; TYPE=${3:-c7i.xlarge}; DISK=${4:-40}
export AWS_PROFILE=${AWS_PROFILE:-personal} AWS_DEFAULT_REGION=us-east-1
cd "$(dirname "$0")/.."
AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
      --query Parameter.Value --output text)
aws ec2 run-instances ${DRY_RUN:+--dry-run} --image-id "$AMI" --instance-type "$TYPE" \
  --subnet-id subnet-54790031 --security-group-ids sg-0bafdcfdab20940e8 --iam-instance-profile Name=wx-compute \
  --instance-initiated-shutdown-behavior terminate --user-data "file://$UD" \
  --block-device-mappings "DeviceName=/dev/xvda,Ebs={VolumeSize=$DISK,VolumeType=gp3,DeleteOnTermination=true}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
  --query 'Instances[0].InstanceId' --output text
