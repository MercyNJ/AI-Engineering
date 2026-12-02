
from pathlib import Path

import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "iris_model.pkl"

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


# --------------------------------------------------
# 2. TRAIN AND SAVE THE MODEL
# --------------------------------------------------

def train_and_save_model():
    iris = load_iris()

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(iris.data, iris.target)

    joblib.dump(model, MODEL_PATH)

    print(f"Model trained and saved to: {MODEL_PATH}")


if not MODEL_PATH.exists():
    train_and_save_model()


# --------------------------------------------------
# 3. LOAD THE TRAINED MODEL
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

print("Trained model loaded successfully.")


# --------------------------------------------------
# 4. CREATE THE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Iris Classifier API",
    description="An API that predicts Iris flower species using a trained Random Forest model.",
    version="1.0"
)


# --------------------------------------------------
# 5. DEFINE THE INPUT DATA STRUCTURE
# --------------------------------------------------

class IrisFeatures(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }
    )


# --------------------------------------------------
# 6. CREATE THE API ENDPOINTS
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "api": "Iris Classifier API",
        "version": "1.0",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(features: IrisFeatures):

    input_data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    confidence = float(probabilities[prediction])

    return {
        "species": CLASS_NAMES[prediction],
        "confidence": f"{confidence:.1%}",
        "probabilities": {
            CLASS_NAMES[i]: f"{probability:.1%}"
            for i, probability in enumerate(probabilities)
        }
    }
