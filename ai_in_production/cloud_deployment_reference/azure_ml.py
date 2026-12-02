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
