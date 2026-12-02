# Responsible AI — Bias, Fairness & Explainability

## Types of bias

1. **Training data bias:** the training set doesn't represent all groups equally (e.g. facial recognition trained mostly on light-skinned faces).
2. **Label bias:** labels reflect human prejudice (e.g. historical loan rejections of women).
3. **Feedback loops:** predictions change the world, which changes future training data (e.g. predictive policing).
4. **Proxy variables:** removing sensitive attributes isn't enough; correlated features (postcode, job title) leak them indirectly.

## Files

| File | Purpose |
|------|---------|
| `fairness_report.py` | Per-group accuracy, false positive rate and false negative rate |
| `shap_explainability.py` | SHAP TreeExplainer and a force plot for a single prediction |
| `responsible_ai_checklist.py` | Checklist to run through on every project |

## Install

```bash
pip install numpy scikit-learn shap
```

## Key rule

For any model making decisions that affect people (loans, hiring, healthcare), always run a fairness audit and use explainability tools before deploying. If you can't explain why the model made a decision, you shouldn't be making that decision automatically.
