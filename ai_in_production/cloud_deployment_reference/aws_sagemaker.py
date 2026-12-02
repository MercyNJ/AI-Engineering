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
