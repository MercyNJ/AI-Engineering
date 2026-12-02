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
