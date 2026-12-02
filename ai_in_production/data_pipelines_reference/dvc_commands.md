# DVC (Data Version Control) Commands

DVC tracks datasets and models alongside code in Git.

```bash
# Initialise DVC in your project
dvc init
git add .dvc
git commit -m "Initialise DVC"

# Track a dataset
dvc add data/transactions.csv
git add data/transactions.csv.dvc .gitignore
git commit -m "Track transactions dataset"

# Push data to remote storage (S3, GCS, etc.)
dvc remote add -d myremote s3://my-bucket/dvc-store
dvc push

# Later: reproduce the full pipeline
dvc repro

# Checkout a previous data version
git checkout v1.0
dvc checkout
```

See `dvc.yaml` for the pipeline stage definitions.
