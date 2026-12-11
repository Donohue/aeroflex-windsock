#!/bin/bash
# Start one live forecast task now (same task as the hourly schedule). Extra arguments
# go to scripts/live_forecast.py, e.g. --issue 2025-09-15T18:00 --compare s3://cavu-wx-rgz2b4/zarr/2025-09.zarr
# (with --issue set, nothing is published to the website bucket).
# Usage: infra/live/run_once.sh [live_forecast args...]; then: aws logs tail /cavu/live --follow
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-personal} AWS_DEFAULT_REGION=us-east-1
cd "$(dirname "$0")/../.."
tf() { terraform -chdir=infra/terraform/live output -raw "$1"; }
CMD=$(python3 -c 'import json,sys; print(json.dumps({"containerOverrides":[{"name":"live","command":sys.argv[1:]}]}))' "$@")
aws ecs run-task --cluster "$(tf cluster)" --task-definition "$(tf task_family)" --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$(tf subnets)],securityGroups=[$(tf security_group)],assignPublicIp=ENABLED}" \
  --overrides "$CMD" --query 'tasks[0].taskArn' --output text
