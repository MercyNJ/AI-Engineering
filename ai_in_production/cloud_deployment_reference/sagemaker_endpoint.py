# Deploy trained model as a real-time endpoint
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type='ml.t2.medium',
)

# Call the endpoint
result = predictor.predict(`5.1, 3.5, 1.4, 0.2`)
print("Prediction:", result)

# Clean up (to avoid being billed!)
predictor.delete_endpoint()
