import pandas as pd
from stats_utils import ttest_independent, bayesian_probability_b_better

class ABTestFramework:
    def __init__(self, data: pd.DataFrame, metric: str = 'opened', group: str = 'variant'):
        self.data = data
        self.metric = metric
        self.group = group
        self.a = data[data[group] == 'A'][metric].values
        self.b = data[data[group] == 'B'][metric].values

    def summary(self):
        df = self.data.groupby(self.group)[self.metric].agg(['mean', 'std', 'count'])
        a = df.loc['A']
        b = df.loc['B']
        uplift = (b['mean'] - a['mean']) / a['mean'] * 100
        return {
            'A': {'mean': a['mean'], 'std': a['std'], 'n': int(a['count'])},
            'B': {'mean': b['mean'], 'std': b['std'], 'n': int(b['count'])},
            'uplift_pct': uplift
        }

    def ttest(self):
        p_value, _ = ttest_independent(self.a, self.b)
        return {'p_value': p_value, 'significant': p_value < 0.05}

    def bayesian(self):
        prob, effect = bayesian_probability_b_better(self.a, self.b)
        return {'prob_b_better': prob, 'avg_effect': effect}
