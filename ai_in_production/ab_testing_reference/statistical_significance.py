from scipy import stats
import numpy as np

# Conversion rates from each variant
# A: 1200 users, 156 conversions (13.0%)
# B:  150 users,  24 conversions (16.0%)
n_a, conv_a = 1200, 156
n_b, conv_b = 150, 24

rate_a = conv_a / n_a
rate_b = conv_b / n_b

# Two-proportion z-test
p_pool = (conv_a + conv_b) / (n_a + n_b)
se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
z = (rate_b - rate_a) / se
p_val = 2 * (1 - stats.norm.cdf(abs(z)))

print(f"Model A: {rate_a:.1%}")
print(f"Model B: {rate_b:.1%}")
print(f"Z-score: {z:.3f}")
print(f"P-value: {p_val:.4f}")
print(f"Significant (p<0.05): {p_val < 0.05}")
print(f"Lift: {(rate_b / rate_a - 1):+.1%}")
