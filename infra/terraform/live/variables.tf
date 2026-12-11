variable "region" {
  type    = string
  default = "us-east-1"
}

variable "profile" {
  description = "AWS CLI profile (the personal account, 630588206808)"
  type        = string
  default     = "personal"
}

variable "project_bucket" {
  type    = string
  default = "cavu-wx-rgz2b4"
}

variable "sns_topic_arn" {
  type    = string
  default = "arn:aws:sns:us-east-1:630588206808:cavu-jobs"
}

variable "subnet_ids" {
  description = "Public subnets for the task (default VPC; the task gets a public IP, so no NAT gateway)"
  type        = list(string)
  default     = ["subnet-54790031"]
}

variable "security_group_id" {
  description = "Outbound-only is enough (NOAA buckets, IEM, S3, ECR)"
  type        = string
  default     = "sg-0bafdcfdab20940e8"
}

variable "model" {
  description = "Model under s3://<project_bucket>/models/"
  type        = string
  default     = "seed3"
}

variable "task_cpu" {
  description = "Fargate CPU units (1024 = 1 vCPU); torch uses one thread per vCPU"
  type        = number
  default     = 2048
}

variable "task_memory" {
  type    = number
  default = 8192
}

variable "schedule_enabled" {
  description = "Turn the hourly schedule on (off until the first image is pushed and a test run passes)"
  type        = bool
  default     = false
}
