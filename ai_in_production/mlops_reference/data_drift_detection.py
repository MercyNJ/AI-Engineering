
# ── 3. Detect data drift ───────────────────────────────────────

import numpy as np


def check_feature_drift(recent_data, baseline_stats):
    """Simple drift check: flag if mean shifts > 2 standard deviations."""

    alerts = []

    for feature, baseline in baseline_stats.items():

        recent_mean = np.mean([
            row[feature] for row in recent_data
        ])

        z_score = abs(
            recent_mean - baseline["mean"]
        ) / baseline["std"]

        if z_score > 2.0:

            alerts.append({
                "feature": feature,
                "z_score": round(z_score, 2),
                "recent_mean": round(recent_mean, 3),
                "baseline_mean": round(baseline["mean"], 3),
            })

    return alerts
