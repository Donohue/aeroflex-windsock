# Live forecast: hourly Fargate task (scripts/live_job.py) + public website bucket behind CloudFront.
#
#   ECR repo cavu-live  <- CodeBuild project cavu-live-image (infra/live/build_image.sh)
#   EventBridge Scheduler, hourly at :20 UTC -> ECS RunTask (cluster cavu, task cavu-live)
#   task writes s3://<project>/live/... and publishes forecast.json to the public bucket
#   CloudFront (OAC) serves the public bucket; the bucket itself is not public
#   failed / unstartable tasks -> EventBridge rule -> SNS cavu-jobs (email)
#
# Existing resources (project bucket, SNS topic, default VPC subnet / SG) are referenced,
# not managed, except the SNS topic policy (managed here so EventBridge may publish).
#
# Usage: see README.md in this directory.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }
  backend "s3" {
    bucket       = "cavu-wx-rgz2b4"
    key          = "tfstate/live.tfstate"
    region       = "us-east-1"
    profile      = "personal"
    use_lockfile = true
    encrypt      = true
  }
}

provider "aws" {
  region  = var.region
  profile = var.profile
  # refuse to touch any other account (e.g. if AWS_ACCESS_KEY_ID / AWS_PROFILE point elsewhere)
  allowed_account_ids = ["630588206808"]
  default_tags {
    tags = { project = "cavu", component = "live", managed_by = "terraform" }
  }
}

data "aws_caller_identity" "me" {}

locals {
  account        = data.aws_caller_identity.me.account_id
  project_bucket = "arn:aws:s3:::${var.project_bucket}"
}

# ------------------------------------------------------------------ public bucket + CloudFront

resource "aws_s3_bucket" "web" {
  bucket_prefix = "cavu-web-"
}

resource "aws_s3_bucket_public_access_block" "web" {
  bucket                  = aws_s3_bucket.web.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "web" {
  bucket = aws_s3_bucket.web.id
  rule { object_ownership = "BucketOwnerEnforced" }
}

resource "aws_s3_bucket_lifecycle_configuration" "web" {
  bucket = aws_s3_bucket.web.id
  rule {
    id     = "expire-history"
    status = "Enabled"
    filter { prefix = "history/" }
    expiration { days = 400 }
  }
}

resource "aws_cloudfront_origin_access_control" "web" {
  name                              = "cavu-web"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

# AWS managed policies
locals {
  cache_optimized = "658327ea-f89d-4fab-a63d-7e88639e58f6" # Managed-CachingOptimized (honors origin Cache-Control)
}

# Access-Control-Allow-Origin: * on every response. The managed SimpleCORS policy left it
# off requests that carried cache-revalidation headers (Cache-Control / If-None-Match), so
# browsers blocked the website's fetch. This one overrides the origin and allows any header.
resource "aws_cloudfront_response_headers_policy" "web" {
  name    = "cavu-web-cors"
  comment = "Public read: Access-Control-Allow-Origin * on every response"
  cors_config {
    access_control_allow_credentials = false
    origin_override                  = true
    access_control_max_age_sec       = 86400
    access_control_allow_origins { items = ["*"] }
    access_control_allow_methods { items = ["GET", "HEAD", "OPTIONS"] }
    access_control_allow_headers { items = ["*"] }
  }
}

resource "aws_cloudfront_distribution" "web" {
  enabled         = true
  comment         = "cavu live forecast (public bucket)"
  price_class     = "PriceClass_100"
  is_ipv6_enabled = true

  origin {
    origin_id                = "web"
    domain_name              = aws_s3_bucket.web.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.web.id
  }

  default_cache_behavior {
    target_origin_id           = "web"
    viewer_protocol_policy     = "redirect-to-https"
    allowed_methods            = ["GET", "HEAD", "OPTIONS"]
    cached_methods             = ["GET", "HEAD"]
    compress                   = true
    cache_policy_id            = local.cache_optimized
    response_headers_policy_id = aws_cloudfront_response_headers_policy.web.id
  }

  restrictions {
    geo_restriction { restriction_type = "none" }
  }
  viewer_certificate { cloudfront_default_certificate = true }
}

resource "aws_s3_bucket_policy" "web" {
  bucket = aws_s3_bucket.web.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "CloudFrontRead"
      Effect    = "Allow"
      Principal = { Service = "cloudfront.amazonaws.com" }
      Action    = "s3:GetObject"
      Resource  = "${aws_s3_bucket.web.arn}/*"
      Condition = { StringEquals = { "AWS:SourceArn" = aws_cloudfront_distribution.web.arn } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.web]
}

# ------------------------------------------------------------------ image: ECR + CodeBuild

resource "aws_ecr_repository" "live" {
  name                 = "cavu-live"
  image_tag_mutability = "MUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "live" {
  repository = aws_ecr_repository.live.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 10 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "codebuild" {
  name              = "/cavu/codebuild"
  retention_in_days = 30
}

data "aws_iam_policy_document" "codebuild_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["codebuild.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "codebuild" {
  name               = "cavu-live-codebuild"
  assume_role_policy = data.aws_iam_policy_document.codebuild_assume.json
}

resource "aws_iam_role_policy" "codebuild" {
  role = aws_iam_role.codebuild.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"], Resource = "${aws_cloudwatch_log_group.codebuild.arn}:*" },
      { Effect = "Allow", Action = "s3:GetObject", Resource = ["${local.project_bucket}/code/live/*", "${local.project_bucket}/raw/hrrr/*"] },
      { Effect = "Allow", Action = "ecr:GetAuthorizationToken", Resource = "*" },
      {
        Effect = "Allow"
        Action = ["ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = aws_ecr_repository.live.arn
      },
    ]
  })
}

resource "aws_codebuild_project" "image" {
  name          = "cavu-live-image"
  description   = "Build and push the cavu live forecast image (infra/live/build_image.sh)"
  service_role  = aws_iam_role.codebuild.arn
  build_timeout = 30

  source {
    type      = "NO_SOURCE"
    buildspec = file("${path.module}/../../live/buildspec.yml")
  }
  artifacts { type = "NO_ARTIFACTS" }

  environment {
    compute_type    = "BUILD_GENERAL1_MEDIUM"
    image           = "aws/codebuild/amazonlinux-x86_64-standard:5.0"
    type            = "LINUX_CONTAINER"
    privileged_mode = true
    environment_variable {
      name  = "ECR_URI"
      value = aws_ecr_repository.live.repository_url
    }
    environment_variable {
      name  = "BUCKET"
      value = var.project_bucket
    }
    environment_variable {
      name  = "SRC_KEY"
      value = "set-by-build_image.sh"
    }
    environment_variable {
      name  = "IMAGE_TAG"
      value = "manual"
    }
  }

  logs_config {
    cloudwatch_logs { group_name = aws_cloudwatch_log_group.codebuild.name }
  }
}

# ------------------------------------------------------------------ ECS task

resource "aws_ecs_cluster" "cavu" {
  name = "cavu"
}

resource "aws_cloudwatch_log_group" "live" {
  name              = "/cavu/live"
  retention_in_days = 30
}

data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "execution" {
  name               = "cavu-live-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# What the job itself may do. NOAA buckets are read anonymously (no permissions needed).
resource "aws_iam_role" "task" {
  name               = "cavu-live-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy" "task" {
  role = aws_iam_role.task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Sid = "ReadModels", Effect = "Allow", Action = "s3:GetObject", Resource = "${local.project_bucket}/models/*" },
      # parity runs (--compare) read the archived month stores
      { Sid = "ReadStores", Effect = "Allow", Action = "s3:GetObject", Resource = "${local.project_bucket}/zarr/*" },
      { Sid = "ListProject", Effect = "Allow", Action = "s3:ListBucket", Resource = local.project_bucket },
      { Sid = "WriteLive", Effect = "Allow", Action = "s3:PutObject", Resource = "${local.project_bucket}/live/*" },
      { Sid = "Publish", Effect = "Allow", Action = "s3:PutObject", Resource = "${aws_s3_bucket.web.arn}/*" },
      { Sid = "Alert", Effect = "Allow", Action = "sns:Publish", Resource = var.sns_topic_arn },
    ]
  })
}

resource "aws_ecs_task_definition" "live" {
  family                   = "cavu-live"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn
  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }
  container_definitions = jsonencode([{
    name      = "live"
    image     = "${aws_ecr_repository.live.repository_url}:latest"
    essential = true
    environment = [
      { name = "BUCKET", value = var.project_bucket },
      { name = "MODEL", value = var.model },
      { name = "PUBLIC_BUCKET", value = aws_s3_bucket.web.id },
      { name = "TOPIC_ARN", value = var.sns_topic_arn },
      { name = "STORE_HOURS", value = "0,12" },
      { name = "THREADS", value = tostring(var.task_cpu / 1024) },
      { name = "LEADS", value = "30min" }, # forecast steps: all (10 min), 30min, hourly
      { name = "AWS_DEFAULT_REGION", value = var.region },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.live.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "live"
      }
    }
  }])
}

# ------------------------------------------------------------------ schedule

data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name               = "cavu-live-scheduler"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

resource "aws_iam_role_policy" "scheduler" {
  role = aws_iam_role.scheduler.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ecs:RunTask", Resource = "${aws_ecs_task_definition.live.arn_without_revision}:*" },
      { Effect = "Allow", Action = "iam:PassRole", Resource = [aws_iam_role.execution.arn, aws_iam_role.task.arn] },
    ]
  })
}

resource "aws_scheduler_schedule" "hourly" {
  name                         = "cavu-live-hourly"
  description                  = "Live forecast for the latest whole hour, 20 min past each hour (HRRR f07 is out by then)"
  schedule_expression          = "cron(20 * * * ? *)"
  schedule_expression_timezone = "UTC"
  state                        = var.schedule_enabled ? "ENABLED" : "DISABLED"
  flexible_time_window { mode = "OFF" }

  target {
    arn      = aws_ecs_cluster.cavu.arn
    role_arn = aws_iam_role.scheduler.arn
    ecs_parameters {
      task_definition_arn = aws_ecs_task_definition.live.arn_without_revision # latest revision
      launch_type         = "FARGATE"
      network_configuration {
        subnets          = var.subnet_ids
        security_groups  = [var.security_group_id]
        assign_public_ip = true
      }
    }
    retry_policy {
      maximum_retry_attempts       = 0
      maximum_event_age_in_seconds = 600
    }
  }
}

# ------------------------------------------------------------------ failure alert

# The job emails its own failures (with the log tail) and exits 2. This catches the rest:
# crashes, out-of-memory kills and tasks that never started (e.g. image pull errors).
resource "aws_cloudwatch_event_rule" "task_failed" {
  name        = "cavu-live-task-failed"
  description = "cavu live task stopped abnormally"
  event_pattern = jsonencode({
    source        = ["aws.ecs"]
    "detail-type" = ["ECS Task State Change"]
    detail = {
      clusterArn = [aws_ecs_cluster.cavu.arn]
      lastStatus = ["STOPPED"]
      "$or" = [
        { containers = { exitCode = [{ "anything-but" = [0, 2] }] } },
        { stopCode = ["TaskFailedToStart"] },
      ]
    }
  })
}

resource "aws_cloudwatch_event_target" "task_failed" {
  rule = aws_cloudwatch_event_rule.task_failed.name
  arn  = var.sns_topic_arn
  input_transformer {
    input_paths = {
      reason = "$.detail.stoppedReason"
      code   = "$.detail.containers[0].exitCode"
      task   = "$.detail.taskArn"
    }
    input_template = "\"cavu live forecast task stopped abnormally: <reason> (exit code <code>). Task <task>. Logs: aws logs tail /cavu/live --since 2h\""
  }
}

# The topic's default policy plus EventBridge publishing (replaces the policy on the existing topic).
resource "aws_sns_topic_policy" "jobs" {
  arn = var.sns_topic_arn
  policy = jsonencode({
    Version = "2008-10-17"
    Id      = "__default_policy_ID"
    Statement = [
      {
        Sid       = "__default_statement_ID"
        Effect    = "Allow"
        Principal = { AWS = "*" }
        Action = ["SNS:GetTopicAttributes", "SNS:SetTopicAttributes", "SNS:AddPermission", "SNS:RemovePermission",
        "SNS:DeleteTopic", "SNS:Subscribe", "SNS:ListSubscriptionsByTopic", "SNS:Publish"]
        Resource  = var.sns_topic_arn
        Condition = { StringEquals = { "AWS:SourceOwner" = local.account } }
      },
      {
        Sid       = "EventBridgeLiveAlerts"
        Effect    = "Allow"
        Principal = { Service = "events.amazonaws.com" }
        Action    = "sns:Publish"
        Resource  = var.sns_topic_arn
        Condition = { ArnEquals = { "aws:SourceArn" = aws_cloudwatch_event_rule.task_failed.arn } }
      },
    ]
  })
}
