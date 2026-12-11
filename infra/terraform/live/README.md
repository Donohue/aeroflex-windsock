# Live forecast infrastructure (Terraform)

Hourly Fargate task that runs `scripts/live_job.py`, plus the public website bucket behind CloudFront. See `main.tf` for the full list.

## Account

The provider and the state backend both use the `personal` CLI profile (account 630588206808), whatever `AWS_PROFILE` your shell has. `allowed_account_ids` makes Terraform stop with an error if the credentials resolve to any other account. That can happen if `AWS_ACCESS_KEY_ID` is set in the environment. If it does, `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN`.

State is in `s3://cavu-wx-rgz2b4/tfstate/live.tfstate`, with S3-native locking.

## Commands

```bash
cd infra/terraform/live
terraform init             # once per checkout
terraform plan             # review
terraform apply

# from the repo root:
infra/live/build_image.sh  # build and push the image from the committed HEAD (CodeBuild)
infra/live/run_once.sh     # one run now (publishes like the hourly run)
infra/live/run_once.sh --issue 2025-09-15T18:00 --compare s3://cavu-wx-rgz2b4/zarr/2025-09.zarr   # parity run, not published
aws logs tail /cavu/live --follow --profile personal
```

- The hourly schedule (:20 UTC) is off until `schedule_enabled = true`, set in `terraform.tfvars` or with `-var`.
- A new model needs no rebuild: set `model` and run `apply`. The task fetches `models/<model>/` at startup.
- A code change needs a commit, then `build_image.sh`. Tasks always run `:latest`.

## Outputs

- `forecast_url`: what `web/app.js` fetches.
- Failures: the job emails its own errors through `cavu-jobs`. An EventBridge rule emails on crashes, out-of-memory kills and tasks that fail to start.
