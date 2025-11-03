from data_generator import generate_synthetic_data
from ab_test import ABTestFramework

df = generate_synthetic_data()
test = ABTestFramework(df)
s = test.summary()
t = test.ttest()
b = test.bayesian()

print(f"UPLIFT: {s['uplift_pct']:.2f}%")
print(f"p-value: {t['p_value']:.2e} → {'Significant' if t['significant'] else 'Not significant'}")
print(f"P(B > A): {b['prob_b_better']:.2%}")
