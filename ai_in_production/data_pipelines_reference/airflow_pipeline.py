from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta


def ingest_data():
    import pandas as pd
    df = pd.read_csv('s3://my-bucket/raw/transactions.csv')
    df.to_parquet('/tmp/raw_transactions.parquet')
    print(f"Ingested {len(df)} rows")


def transform_data():
    import numpy as np
    import pandas as pd
    df = pd.read_parquet('/tmp/raw_transactions.parquet')
    df['amount_log'] = np.log1p(df['amount'].clip(lower=0))
    df['hour_of_day'] = pd.to_datetime(df['timestamp']).dt.hour
    df['is_weekend'] = (pd.to_datetime(df['timestamp']).dt.dayofweek >= 5).astype(int)
    df.to_parquet('/tmp/features.parquet')
    print(f"Transformed {len(df)} rows, {df.shape[1]} features")


def train_model():
    import pandas as pd
    from sklearn.ensemble import GradientBoostingClassifier
    import joblib

    df = pd.read_parquet('/tmp/features.parquet')
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']

    model = GradientBoostingClassifier(n_estimators=200)
    model.fit(X, y)
    joblib.dump(model, '/models/fraud_detector.pkl')
    print("Model saved")


default_args = {
    'owner': 'ml-team',
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'email_on_failure': True,
    'email': ['ml-team@company.com'],
}

with DAG(
    dag_id='fraud_detection_pipeline',
    default_args=default_args,
    schedule_interval='@daily',    # runs every day
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['ml', 'fraud'],
) as dag:

    ingest = PythonOperator(task_id='ingest_data', python_callable=ingest_data)
    transform = PythonOperator(task_id='transform_data', python_callable=transform_data)
    train = PythonOperator(task_id='train_model', python_callable=train_model)

    ingest >> transform >> train   # dependency chain
