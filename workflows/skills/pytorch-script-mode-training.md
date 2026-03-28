---
name: pytorch-script-mode-training
description: Train a custom PyTorch model on SageMaker using script mode with ModelTrainer. Uploads your local training script, configures data channels from S3, and launches a managed training job.
---

# PyTorch Script Mode Training

Train a custom PyTorch model on SageMaker using script mode. Your training script runs inside a SageMaker-managed PyTorch container with your data streamed from S3.

## Prerequisites
<!-- - An IAM role ARN with SageMaker permissions -->
- Training data uploaded to S3
- A local training script directory containing your `custom_script.py` and any dependencies (`pytorch_model_def.py`, `requirements.txt`)
- AWS credentials configured

## Inputs needed from the user
- **Training script location**: local directory path (e.g., `/Users/jamjee/workplace/sagemaker-pysdk-mcp/basic-script-mode`)
- **Training script name**: entry point file (e.g., `custom_script.py`)
- **Framework**: `PyTorch` with a version (e.g., `2.0.1`)
- **Train data S3 URI**: e.g., `s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/data/train/`
- **Test data S3 URI**: e.g., `s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/data/test/`
- **Instance type**: e.g., `ml.m5.xlarge`
- **Role ARN**: SageMaker execution role
- **Output S3 path**: where model artifacts are saved

## Steps

### 1. Understand the CreateTrainingJob API
Use `describe_operation("CreateTrainingJob")` to see the full schema. Key fields for script mode:
- `AlgorithmSpecification.TrainingImage`: The PyTorch framework container image URI
- `AlgorithmSpecification.TrainingInputMode`: Set to `"File"`
- `InputDataConfig`: Channels for `train` and `test` data from S3
- `OutputDataConfig.S3OutputPath`: Where model artifacts go
- `ResourceConfig`: Instance type and count
- `StoppingCondition.MaxRuntimeInSeconds`: Timeout
- `HyperParameters`: Including `sagemaker_program` (entry point script name) and `sagemaker_submit_directory` (S3 URI of uploaded source code)

### 2. Upload the training source code to S3
Before calling CreateTrainingJob, the training script directory needs to be uploaded to S3 as a tar.gz archive. This is typically done outside the MCP server:

```bash
cd /Users/jamjee/workplace/sagemaker-pysdk-mcp/basic-script-mode
tar czf /tmp/sourcedir.tar.gz custom_script.py pytorch_model_def.py requirements.txt
aws s3 cp /tmp/sourcedir.tar.gz s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/source/sourcedir.tar.gz
```

Alternatively, if using the SageMaker Python SDK's `ModelTrainer`, it handles this upload automatically.

### 3. Get the PyTorch container image URI
The training image depends on the region, framework version, and Python version. For PyTorch 2.0.1 on CPU in us-east-1:

```
763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.0.1-cpu-py310-ubuntu20.04-sagemaker
```

Use `describe_operation("CreateTrainingJob")` to check `AlgorithmSpecification.TrainingImage` format.

### 4. Create the training job
Use `call_operation("CreateTrainingJob", {...})` with:

```json
{
  "TrainingJobName": "hotel-ranking-pytorch-<timestamp>",
  "RoleArn": "<your-role-arn>",
  "AlgorithmSpecification": {
    "TrainingImage": "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.0.1-cpu-py310-ubuntu20.04-sagemaker",
    "TrainingInputMode": "File"
  },
  "InputDataConfig": [
    {
      "ChannelName": "train",
      "DataSource": {
        "S3DataSource": {
          "S3DataType": "S3Prefix",
          "S3Uri": "s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/data/train/"
        }
      }
    },
    {
      "ChannelName": "test",
      "DataSource": {
        "S3DataSource": {
          "S3DataType": "S3Prefix",
          "S3Uri": "s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/data/test/"
        }
      }
    }
  ],
  "OutputDataConfig": {
    "S3OutputPath": "s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/output/"
  },
  "ResourceConfig": {
    "InstanceType": "ml.m5.xlarge",
    "InstanceCount": 1,
    "VolumeSizeInGB": 30
  },
  "StoppingCondition": {
    "MaxRuntimeInSeconds": 3600
  },
  "HyperParameters": {
    "sagemaker_program": "custom_script.py",
    "sagemaker_submit_directory": "s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/source/sourcedir.tar.gz"
  }
}
```

**Decision point:** If you get `ResourceLimitExceeded`, try `ml.m5.large` or `ml.m4.xlarge`.

### 5. Monitor the job
Use `call_operation("DescribeTrainingJob", {"TrainingJobName": "<job-name>"})` to check `TrainingJobStatus`. Poll until it reaches `Completed`, `Failed`, or `Stopped`.

### 6. Generate a standalone script
Use `generate_code("CreateTrainingJob", {...})` with the same parameters to get a reusable Python script.

## Using ModelTrainer (PySDK alternative)
If you prefer the SageMaker Python SDK's `ModelTrainer` instead of raw boto3, the equivalent code is:

```python
from sagemaker.train.model_trainer import ModelTrainer

trainer = ModelTrainer(
    training_mode="ScriptMode",
    algorithm_name="PyTorch",
    algorithm_version="2.0.1",
    source_code="/Users/jamjee/workplace/sagemaker-pysdk-mcp/basic-script-mode",
    entry_point="custom_script.py",
    instance_type="ml.m5.xlarge",
    instance_count=1,
    role="<your-role-arn>",
    train_data="s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/data/train/",
    test_data="s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/data/test/",
    output_path="s3://sagemaker-us-east-1-917974206237/hotel-ranking-pytorch/output/",
)
trainer.train()
```

ModelTrainer handles source code upload, container image resolution, and job creation automatically.

## Error Recovery
- **ResourceLimitExceeded**: Try a smaller instance type or request a service limit increase.
- **AlgorithmError**: Check CloudWatch logs — usually a script error. Verify `custom_script.py` runs locally first.
- **ValidationException**: Use `describe_operation("CreateTrainingJob")` to check required fields.
- **S3 access denied**: Verify the IAM role has `s3:GetObject` on the data paths and `s3:PutObject` on the output path.

## Best Practices
- Always set `MaxRuntimeInSeconds` to avoid runaway costs.
- Use a session tag (e.g., `"hotel-ranking-exp-1"`) to group related operations.
- Test your training script locally before submitting to SageMaker.
- Include `requirements.txt` in your source directory for additional pip dependencies.
- Use `generate_code` to save a standalone script for reproducibility.
