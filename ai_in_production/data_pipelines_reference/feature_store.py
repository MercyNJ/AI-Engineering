# pip install feast
from feast import FeatureStore, FeatureView, Entity, Field
from feast.types import Float64, Int64
from datetime import timedelta

# Define an entity (what the features are about)
transaction = Entity(name="transaction_id", join_keys=["transaction_id"])

# Define a feature view (a set of features with a source)
transaction_features = FeatureView(
    name="transaction_features",
    entities=[transaction],
    ttl=timedelta(days=1),
    schema=[
        Field(name="amount_log", dtype=Float64),
        Field(name="hour_of_day", dtype=Int64),
        Field(name="is_weekend", dtype=Int64),
    ],
    online=True,
    # source=...,  # In a real repo, add a data source, e.g. FileSource(path=..., timestamp_field="event_timestamp")
)

# Get features for training (point-in-time correct)
store = FeatureStore(repo_path="feature_repo/")

# entity_df: a DataFrame with a "transaction_id" column and an "event_timestamp" column
# entity_df = ...
training_df = store.get_historical_features(
    entity_df=entity_df,
    features=["transaction_features:amount_log",
              "transaction_features:hour_of_day"],
).to_df()

# Get features for serving (real-time)
feature_vector = store.get_online_features(
    features=["transaction_features:amount_log"],
    entity_rows=[{"transaction_id": "txn_001"}],
).to_dict()
