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
