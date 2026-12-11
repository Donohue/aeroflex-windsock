#!/bin/bash
# Launch the live forecast test (infra/live-test-userdata.sh) on one on-demand CPU instance.
# Usage: infra/launch_live_test.sh [instance type, default c7i.xlarge]   (DRY_RUN=1 to check permissions)
set -euo pipefail
TYPE=${1:-c7i.xlarge}
export AWS_PROFILE=${AWS_PROFILE:-personal} AWS_DEFAULT_REGION=us-east-1
cd "$(dirname "$0")/.."
AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
      --query Parameter.Value --output text)
aws ec2 run-instances ${DRY_RUN:+--dry-run} --image-id "$AMI" --instance-type "$TYPE" \
  --subnet-id subnet-54790031 --security-group-ids sg-0bafdcfdab20940e8 --iam-instance-profile Name=wx-compute \
  --instance-initiated-shutdown-behavior terminate --user-data file://infra/live-test-userdata.sh \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=cavu-live-test}]" \
  --query 'Instances[0].InstanceId' --output text
