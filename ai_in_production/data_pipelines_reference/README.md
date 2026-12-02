# Data Pipelines Reference — Airflow, Feature Stores & Data Versioning

## What is a data pipeline?

A sequence of steps that moves data from its source (database, API, files) through transformation, validation and storage, ready for model training or serving.

```
Raw data (DB, API, S3)
      ↓
Ingestion (collect + validate)
      ↓
Transformation (clean, engineer features)
      ↓
Storage (data warehouse or feature store)
      ↓
Model training / serving
```

## Files

| File | Purpose |
|------|---------|
| `airflow_pipeline.py` | Airflow DAG: ingest → transform → train |
| `feature_store.py` | Feast entity, feature view, training and online retrieval |
| `dvc_commands.md` | DVC command cheat sheet (init, add, push, repro, checkout) |
| `dvc.yaml` | DVC pipeline stages (prepare, train) |
| `data_validation.py` | Great Expectations data quality checks |

## Install

```bash
pip install apache-airflow pandas pyarrow scikit-learn joblib
pip install feast
pip install dvc
pip install great_expectations
```

## Key takeaways

- Pipelines automate the flow from raw data to model-ready features.
- Airflow orchestrates multi-step pipelines with scheduling, retries and alerting.
- Feature stores ensure training-serving consistency: same features in both contexts.
- DVC versions datasets and models alongside code for reproducible experiments.
- Always validate data quality before training.

