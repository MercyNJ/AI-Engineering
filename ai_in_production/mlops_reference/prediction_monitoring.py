
# ── 2. Monitor model predictions in production ─────────────────

import json
from datetime import datetime


def log_prediction(input_features, prediction, confidence, latency_ms):
    """Log every prediction for monitoring."""

    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "input": input_features,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": latency_ms,
    }

    # In production: write to BigQuery, Datadog, or CloudWatch
    with open("predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
