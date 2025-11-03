from scipy import stats
import pymc as pm
import numpy as np

def ttest_independent(a, b):
    """Welch's t-test for unequal variances."""
    stat, p = stats.ttest_ind(b, a, equal_var=False)
    return p, stat

def bayesian_probability_b_better(a, b, samples=5000):
    """Bayesian A/B test using Beta-Bernoulli model."""
    with pm.Model():
        p_a = pm.Beta('p_a', 1, 1)
        p_b = pm.Beta('p_b', 1, 1)
        pm.Bernoulli('obs_a', p_a, observed=a)
        pm.Bernoulli('obs_b', p_b, observed=b)
        delta = pm.Deterministic('delta', p_b - p_a)
        trace = pm.sample(samples, tune=1000, return_inferencedata=False, progressbar=False)
    prob_b_better = (trace['delta'] > 0).mean()
    effect = trace['delta'].mean()
    return prob_b_better, effect
