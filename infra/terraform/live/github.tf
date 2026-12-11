# GitHub Actions (.github/workflows/live-image.yml) builds the live image on pushes to main
# and pushes it to ECR. It assumes this role through GitHub's OIDC provider: short-lived
# credentials, no AWS keys stored in GitHub, and only main of DonohueTech/cavu may assume it.

variable "github_sub_prefix" {
  description = "The repo's OIDC subject prefix. It uses GitHub's immutable form (owner and repo IDs), see: gh api repos/DonohueTech/cavu/actions/oidc/customization/sub"
  type        = string
  default     = "repo:DonohueTech@92525350/cavu@1454473209"
}

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "github_assume" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["${var.github_sub_prefix}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "github_ecr" {
  name                 = "cavu-github-ecr"
  assume_role_policy   = data.aws_iam_policy_document.github_assume.json
  max_session_duration = 3600
}

resource "aws_iam_role_policy" "github_ecr" {
  role = aws_iam_role.github_ecr.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ecr:GetAuthorizationToken", Resource = "*" },
      {
        Effect = "Allow"
        Action = ["ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = aws_ecr_repository.live.arn
      },
      # the HRRR static GRIB baked into the image
      { Effect = "Allow", Action = "s3:GetObject", Resource = "${local.project_bucket}/raw/hrrr/*" },
    ]
  })
}

output "github_role_arn" {
  value = aws_iam_role.github_ecr.arn
}
