
# ── 1. Version control your models with MLflow ─────────────────

import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-classifier")

X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Every training run is tracked automatically
with mlflow.start_run(run_name="random-forest-v2"):

    # Log parameters
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 5)

    # Train
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Log metrics
    accuracy = accuracy_score(
        y_test,
        model.predict(X_test)
    )

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("test_size", len(X_test))

    # Save the model to the registry
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="IrisClassifier"
    )

    print(f"Accuracy: {accuracy:.2%}")
    print("Model logged to MLflow!")
