import joblib

from traffic_splitting import get_model_variant

model_a = joblib.load('model_a.pkl')  # current production model
model_b = joblib.load('model_b.pkl')  # challenger model


def log_prediction(user_id, variant, prediction, features):
    """Stand-in: replace with real logging (DB, log pipeline, etc.)."""
    print(f"user={user_id} variant={variant} prediction={prediction}")


def predict(user_id, features, experiment="v2-experiment"):
    variant = get_model_variant(user_id, experiment, traffic_pct=10)
    model = model_b if variant == "B" else model_a

    prediction = model.predict([features])[0]

    # Log for analysis
    log_prediction(user_id=user_id, variant=variant,
                   prediction=prediction, features=features)
    return prediction
