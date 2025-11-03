import numpy as np
import pandas as pd

def generate_synthetic_data(n_users=10000, rate_a=0.20, rate_b=0.25, seed=42):
    """Generate synthetic A/B data for binary metric (e.g., email open)."""
    np.random.seed(seed)
    a = pd.DataFrame({
        'user_id': range(1, n_users + 1),
        'variant': 'A',
        'opened': np.random.binomial(1, rate_a, n_users)
    })
    b = pd.DataFrame({
        'user_id': range(n_users + 1, 2 * n_users + 1),
        'variant': 'B',
        'opened': np.random.binomial(1, rate_b, n_users)
    })
    return pd.concat([a, b], ignore_index=True)
