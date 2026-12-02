# pip install great_expectations
# Note: uses the legacy ge.from_pandas API (Great Expectations < 1.0)
import great_expectations as ge
import pandas as pd

df = ge.from_pandas(pd.read_parquet('/tmp/features.parquet'))

# Define expectations
df.expect_column_to_exist("amount_log")
df.expect_column_values_to_not_be_null("amount_log")
df.expect_column_values_to_be_between("hour_of_day", min_value=0, max_value=23)
df.expect_column_values_to_be_in_set("is_weekend", [0, 1])

# Run validation
result = df.validate()

if not result['success']:
    failed = [r for r in result['results'] if not r['success']]
    raise ValueError(f"Data quality check failed: {failed}")
