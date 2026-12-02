# A/B Testing ML Models

How do you know a new model is actually better before rolling it out to all users? A/B testing compares two models on real traffic, safely and with statistical rigour.

## Why A/B test?

Offline metrics (CV accuracy, RMSE) do not always match online impact:

- Training data doesn't perfectly reflect production traffic.
- The metric you optimise offline isn't the metric you care about.
- User behaviour changes in response to model predictions.

## Architecture

```
Incoming request
       ↓
Traffic Splitter (e.g. 90% / 10%)
    ↙              ↘
Model A (control)   Model B (challenger)
    ↓                    ↓
Predict + log       Predict + log
    ↓                    ↓
Collect metrics → Compare → Decide
```

## Files

| File | Purpose |
|------|---------|
| `traffic_splitting.py` | Consistent hash-based variant assignment |
| `model_serving.py` | Loads both models and routes predictions by variant |
| `statistical_significance.py` | Two-proportion z-test for conversion rates |
| `shadow_mode.py` | Run the challenger on all traffic without showing its output |
| `canary_release.py` | Gradual rollout stages (1% → 100%) |

## Install

```bash
pip install numpy scipy joblib
```

## Key takeaways

- Offline metrics don't always predict online performance; always A/B test in production.
- Use consistent hashing so the same user always gets the same variant.
- Require statistical significance (p < 0.05) before declaring a winner.
- Shadow mode is safest: test new models on real traffic with zero user risk.
- Canary releases catch issues at 1% before they affect 100% of users.
