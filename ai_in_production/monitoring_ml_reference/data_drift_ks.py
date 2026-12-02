import numpy as np
from scipy import stats
import pandas as pd

# Reference statistics (from training data)
reference_mean = 5.2
reference_std = 1.8

# Production data (last 1000 requests)
production_data = np.random.normal(6.1, 2.1, 1000)  # drifted!

# Statistical test: is the distribution the same?
# (Passing a frozen distribution's cdf avoids an args bug in some newer scipy versions
#  that break stats.kstest(data, 'norm', args=(mean, std)))
stat, p_value = stats.kstest(production_data,
                             stats.norm(reference_mean, reference_std).cdf)
print(f"KS statistic: {stat:.4f}")
print(f"P-value:      {p_value:.4f}")
print(f"Drift detected: {p_value < 0.05}")
