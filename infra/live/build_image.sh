#!/bin/bash
# Build and push the live forecast image from the committed HEAD (CodeBuild; no local Docker).
# Usage: infra/live/build_image.sh      (uncommitted changes are not included)
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-personal} AWS_DEFAULT_REGION=us-east-1
cd "$(dirname "$0")/../.."
BUCKET=cavu-wx-rgz2b4
SHA=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain -- windsock scripts config infra/live)" ] || echo "warning: uncommitted changes are not in the image" >&2
KEY=code/live/$SHA.tar.gz
git archive HEAD | gzip | aws s3 cp - "s3://$BUCKET/$KEY" --only-show-errors
ID=$(aws codebuild start-build --project-name cavu-live-image \
  --environment-variables-override "name=SRC_KEY,value=$KEY" "name=IMAGE_TAG,value=$SHA" \
  --query build.id --output text)
echo "build $ID (image tag $SHA)"
while :; do
  STATUS=$(aws codebuild batch-get-builds --ids "$ID" --query 'builds[0].buildStatus' --output text)
  [ "$STATUS" = IN_PROGRESS ] || break
  sleep 20
done
echo "build $STATUS"
[ "$STATUS" = SUCCEEDED ] || { echo "logs: aws logs tail /cavu/codebuild --since 1h" >&2; exit 1; }
