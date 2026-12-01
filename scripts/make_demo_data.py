"""Create a small demo file that contains NO real customer.
We take 300 random customers and shuffle every column separately, so each row mixes
values from different people. The columns look realistic, but no row is a real person.
"""
import numpy as np

from src.data import PROJECT_ROOT, load_raw_data

N_ROWS = 300
OUTPUT = PROJECT_ROOT / "data" / "demo_customers.csv"

sample = load_raw_data().sample(N_ROWS, random_state=7).reset_index(drop=True)
rng = np.random.default_rng(7)
for col in sample.columns:
    sample[col] = rng.permutation(sample[col].values)
sample["Customer_ID"] = range(900001, 900001 + N_ROWS)  # fake IDs
sample = sample.drop(columns="churn")                   # new customers

sample.to_csv(OUTPUT, index=False)
print(f"Demo file with {N_ROWS} fake customers saved to {OUTPUT}")