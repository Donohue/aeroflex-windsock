output "forecast_url" {
  description = "What web/app.js fetches"
  value       = "https://${aws_cloudfront_distribution.web.domain_name}/forecast.json"
}

output "public_bucket" {
  value = aws_s3_bucket.web.id
}

output "cloudfront_id" {
  value = aws_cloudfront_distribution.web.id
}

output "ecr_repository" {
  value = aws_ecr_repository.live.repository_url
}

output "cluster" {
  value = aws_ecs_cluster.cavu.name
}

output "task_family" {
  value = aws_ecs_task_definition.live.family
}

output "subnets" {
  value = join(",", var.subnet_ids)
}

output "security_group" {
  value = var.security_group_id
}
