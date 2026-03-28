---
name: sft-fine-tuning-skill
description: Interactive SFT fine-tuning guided by an AI agent with error recovery.
---

# SFT Fine-Tuning Skill

## Prerequisites
<!-- - An IAM role ARN with SageMaker permissions -->
- Training data uploaded to S3
- A model ARN (use `call_operation` with `ListHubContents` to find models)

## Steps

### 1. Discover the model
Use `describe_operation("DescribeHubContent")` to understand the API, then
`call_operation("DescribeHubContent", ...)` to get model metadata including
supported training types and hyperparameters.

### 2. Create the training job
Use `call_operation("CreateTrainingJob", ...)` with the following key parameters:
- `TrainingJobName`: A unique name for the job
- `RoleArn`: IAM role with SageMaker permissions
- `OutputDataConfig.S3OutputPath`: Where to store model artifacts
- `ServerlessJobConfig`: Configure with `BaseModelArn`, `JobType: FineTuning`,
  `CustomizationTechnique: SFT`, and `AcceptEula: true`
- `InputDataConfig`: Training data channel pointing to your S3 dataset
- `StoppingCondition.MaxRuntimeInSeconds`: Set a timeout to avoid runaway costs

**Decision point:** If the model doesn't support LORA, try FULL training type.

### 3. Monitor the job
Use `call_operation("DescribeTrainingJob", {"TrainingJobName": "..."})` to check
the `TrainingJobStatus` field. Poll until it reaches `Completed`, `Failed`, or
`Stopped`.

### 4. Review results
Once completed, inspect `ModelArtifacts.S3ModelArtifacts` from the describe
response to locate the trained model output.

## Error Recovery
- If `ResourceLimitExceeded`: Try a smaller instance type or use serverless training.
- If `ValidationException`: Use `describe_operation` to check parameter requirements.
- If the job fails with `AlgorithmError`: Check training data format and hyperparameters.
- If `ResourceNotFound`: Verify the model ARN and S3 paths are correct.

## Best Practices
- Always set `MaxRuntimeInSeconds` to avoid runaway costs.
- Use a session tag to group related operations for later export.
- Start with default hyperparameters before tuning.
- Use `list_operations(category="Training")` to discover related APIs.
