# Deploying ML on the Cloud

## Covered

- AWS SageMaker
- SageMaker Endpoints
- Google Cloud Vertex AI
- Azure Machine Learning
- Choosing a Cloud Platform
- Serverless Inference — AWS Lambda
- Cost Optimisation

Production systems need scalable, managed infrastructure. The three major cloud platforms each have dedicated ML services.

## AWS SageMaker

AWS SageMaker is the most comprehensive ML platform — training, hosting, and monitoring in one service.

```python
import sagemaker
from sagemaker.sklearn import SKLearn

session = sagemaker.Session()
role    = sagemaker.get_execution_role()

# Upload data to S3
bucket = session.default_bucket()
s3_train = session.upload_data('train.csv', bucket=bucket, key_prefix='data')

# Define estimator
estimator = SKLearn(
    entry_point='train.py',
    framework_version='1.2-1',
    instance_type='ml.m5.large',
    instance_count=1,
    role=role,
)

# Train on managed infrastructure
estimator.fit({'train': s3_train})
```

## SageMaker Endpoints

```python
# Deploy trained model as a real-time endpoint
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type='ml.t2.medium',
)

# Call the endpoint
result = predictor.predict(`5.1, 3.5, 1.4, 0.2`)
print("Prediction:", result)

# Clean up (or you'll be billed!)
predictor.delete_endpoint()
```

## Google Cloud Vertex AI

```python
from google.cloud import aiplatform

aiplatform.init(project='your-project-id', location='us-central1')

# Create a training job
job = aiplatform.CustomContainerTrainingJob(
    display_name='my-rf-training',
    container_uri='gcr.io/your-project/trainer:latest',
)

model = job.run(
    dataset=dataset,
    model_display_name='my-classifier',
    machine_type='n1-standard-4',
    replica_count=1,
)

# Deploy to endpoint
endpoint = model.deploy(
    machine_type='n1-standard-2',
    min_replica_count=1,
    max_replica_count=5,  # auto-scales!
)

# Predict
response = endpoint.predict(instances=`5.1, 3.5, 1.4, 0.2`)
```

## Azure Machine Learning

```python
from azure.ai.ml import MLClient, command
from azure.ai.ml.entities import Environment, AmlCompute
from azure.identity import DefaultAzureCredential

client = MLClient(DefaultAzureCredential(),
                  subscription_id="...", resource_group_name="...",
                  workspace_name="my-workspace")

# Create a compute cluster
compute = AmlCompute(name="cpu-cluster", size="STANDARD_DS3_V2",
                     min_instances=0, max_instances=4)
client.compute.begin_create_or_update(compute).wait()

# Submit training job
job = command(
    code="./src",
    command="python train.py --data ${{inputs.training_data}}",
    environment="AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1",
    compute="cpu-cluster",
    inputs={"training_data": "azureml:my_data:1"},
)
client.jobs.create_or_update(job)
```

## Choosing a Cloud Platform

| Factor | AWS | GCP | Azure |
| ------ | --- | --- | ----- |
| ML tooling | SageMaker (mature, complex) | Vertex AI (clean API) | Azure ML (enterprise) |
| Data services | S3, Redshift | BigQuery, GCS | Azure Blob, Synapse |
| Pricing | Complex | Simpler | Enterprise contracts |
| Best if you use | AWS ecosystem | Google products / GCP | Microsoft / Azure |

## Serverless Inference — AWS Lambda

For low-traffic endpoints, serverless is cheaper than always-on instances:

```python
# lambda_function.py
import json
import boto3
import numpy as np

# Load model from S3 on cold start
import joblib, io

s3 = boto3.client('s3')
obj = s3.get_object(Bucket='my-bucket', Key='model.pkl')
model = joblib.load(io.BytesIO(obj['Body'].read()))

def lambda_handler(event, context):
    data = json.loads(event['body'])
    features = np.array(data['features']).reshape(1, -1)
    prediction = model.predict(features)[0]
    return {
        'statusCode': 200,
        'body': json.dumps({'prediction': int(prediction)})
    }
```

## Cost Optimisation

- Use **spot instances** (AWS) or **preemptible VMs** (GCP) for training — 60–90% cheaper
- Set **auto-shutdown** on training jobs
- Deploy small models to **serverless** endpoints — pay per request, not per hour
- Use **model caching** — avoid reloading large models on every request
- Monitor usage with **cost alerts** — set budgets before deploying
