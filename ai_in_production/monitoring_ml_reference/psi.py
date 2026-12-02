import numpy as np


def psi(expected, actual, buckets=10):
    """Population Stability Index: how much a distribution has shifted."""
    # Use the expected data's bin edges for both so the buckets line up
    edges = np.histogram_bin_edges(expected, bins=buckets)
    expected_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=edges)[0] / len(actual)

    # Avoid log(0)
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)

    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))


# Example data (replace with your real training and production samples)
reference_data = np.random.normal(5.2, 1.8, 1000)
production_data = np.random.normal(6.1, 2.1, 1000)  # drifted!

psi_value = psi(reference_data, production_data)
print(f"PSI: {psi_value:.4f}")
print("Interpretation:",
      "No change" if psi_value < 0.1 else
      "Moderate drift" if psi_value < 0.2 else
      "Significant drift")
