# Monitoring ML in Production — Drift, Alerts & Retraining

Models degrade over time as the real world changes, so production ML needs continuous monitoring.

## Why models degrade

- **Data drift:** the input distribution shifts (e.g. new customer demographics).
- **Concept drift:** the relationship between inputs and outputs changes (e.g. fraud patterns evolve).
- **Upstream changes:** a data pipeline changes column names or units.
- **Infrastructure issues:** latency spikes, memory leaks, GPU errors.

## Files

| File | Purpose |
|------|---------|
| `data_drift_ks.py` | Detect input drift with the Kolmogorov-Smirnov test |
| `psi.py` | Population Stability Index (PSI) and its interpretation || `prediction_monitor.py` | `PredictionMonitor` class: tracks the positive-prediction rate and alerts on drift |
| `structured_logging.py` | JSON-structured prediction logging (request id, latency, features) |
| `retrain_pipeline.py` | Drift-triggered retraining with a promotion threshold |

## Install

```bash
pip install numpy scipy pandas scikit-learn joblib
```

## Key takeaways

- Models degrade due to data drift (input distribution) and concept drift (label relationship).
- Use the KS test or PSI to detect statistical changes in input features.
- Monitor the prediction distribution; unexpected shifts signal problems.
- Log every prediction with features, latency and timestamp for retrospective analysis.
- Automate retraining when drift is detected, but validate before promoting.

