
# MLOps — CI/CD, Monitoring & Model Registry

MLOps is the set of practices that makes AI systems reliable, reproducible, and maintainable.

## Key Concept

### MLOps

MLOps (Machine Learning Operations) applies software engineering best practices — version control, CI/CD, monitoring, testing — to machine learning systems.

It answers: how do you keep a model working correctly over time, without manual intervention?

## Why Models Break in Production

### 1. Data drift

The distribution of incoming data shifts.

Example: a fraud detection model trained before COVID-19 may not recognise new fraud patterns that emerged during it.

### 2. Concept drift

The relationship between features and labels changes.

Example: 'high account balance' used to predict low fraud risk — but fraudsters now target high-balance accounts.

### 3. Data quality issues

An upstream system changes its data format. A field that was always a number now sometimes sends null.

### 4. Software dependencies change

A library update changes the default behaviour of a function your model relies on.

## The MLOps Stack

- `mlflow_model_registry.py` — tracks training runs, parameters, metrics, and model artifacts.
- `prediction_monitoring.py` — logs prediction inputs, outputs, confidence, and latency.
- `data_drift_detection.py` — checks for changes in incoming feature data.
- `.github/workflows/ml-pipeline.yml` — defines a GitHub Actions CI/CD pipeline.

## Real-World Example

### Monitoring a credit scoring model

A Kenyan microfinance lender deploys a credit scoring model.

Every week, an automated job checks:

- Has the distribution of loan amounts shifted?
- Has the average customer age changed?
- Is the model's approval rate drifting?

If any metric crosses a threshold, an alert fires and the team retrains the model on fresh data.

Without this monitoring, the model would quietly degrade — still approving loans, but with increasing default rates.

## A Minimal CI/CD Pipeline with GitHub Actions

The workflow in `.github/workflows/ml-pipeline.yml` runs when changes are pushed to files under `data/` or `src/`.

It checks out the repository, sets up Python, installs dependencies, runs tests, trains a model, evaluates it, and runs a deployment script.

## Key Takeaways

- Version control your models using MLflow.
- Log every prediction for monitoring.
- Monitor data drift.
- Automate testing and model evaluation using CI/CD.
- Set alerts when model performance drops below its baseline.

Start simple and add complexity as your ML system grows.
