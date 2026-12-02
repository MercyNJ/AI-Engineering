import numpy as np
import shap
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Example data (replace with your own X_train, X_test, y_train, feature_names)
X, y = make_classification(n_samples=500, n_features=6, random_state=42)
feature_names = [f"feature_{i}" for i in range(X.shape[1])]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# Train a model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Create a SHAP explainer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Older SHAP returns a list (one array per class); newer returns a 3D array
# shaped (samples, features, classes). Pick the positive-class values either way.
if isinstance(shap_values, list):
    sv_positive = shap_values[1]
else:
    sv_positive = shap_values[:, :, 1]

# For a single prediction: which features mattered most?
try:
    shap.initjs()  # needed in notebooks (requires IPython)
except Exception:
    pass  # not in a notebook; matplotlib=True below handles plotting
shap.force_plot(
    explainer.expected_value[1],
    sv_positive[0],   # first test example, positive class
    X_test[0],
    feature_names=feature_names,
    matplotlib=True,  # remove in a notebook to get the interactive plot
)
# This shows: "feature X pushed the prediction from 0.4 to 0.8 (positive)
#              feature Y pulled it down from 0.8 to 0.75 (negative)"
