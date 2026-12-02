from sklearn.metrics import confusion_matrix
import numpy as np


# Evaluate your model separately for each demographic group
def fairness_report(y_true, y_pred, sensitive_attr, group_name):
    """Check if error rates differ between groups."""
    groups = np.unique(sensitive_attr)
    print(f"\n=== Fairness report for: {group_name} ===")
    for group in groups:
        mask = sensitive_attr == group
        group_true = y_true[mask]
        group_pred = y_pred[mask]
        acc = np.mean(group_true == group_pred)
        # False positive rate (wrongly approved)
        fpr = np.sum((group_pred == 1) & (group_true == 0)) / max(np.sum(group_true == 0), 1)
        # False negative rate (wrongly denied)
        fnr = np.sum((group_pred == 0) & (group_true == 1)) / max(np.sum(group_true == 1), 1)
        print(f"  Group '{group}': Accuracy={acc:.1%}, FPR={fpr:.1%}, FNR={fnr:.1%}")


# Example usage (loan approval model)
# y_true = actual loan repayment outcomes
# y_pred = model's approved/denied predictions
# sensitive_attr = applicant gender (0=male, 1=female)
# fairness_report(y_true, y_pred, sensitive_attr, "gender")

if __name__ == "__main__":
    # Quick demo with random data
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, 500)
    y_pred = rng.integers(0, 2, 500)
    sensitive_attr = rng.integers(0, 2, 500)
    fairness_report(y_true, y_pred, sensitive_attr, "gender")
