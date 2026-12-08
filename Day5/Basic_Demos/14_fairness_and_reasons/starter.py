"""Day 5 | Slide 14 | Fairness and reason codes (starter)."""

# %% Setup

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
customers = pd.read_parquet(ROOT / "checkpoints" / "customers_clean.parquet")
scores = pd.read_parquet(ROOT / "checkpoints" / "churn_scores.parquet")        # the Day 3 churn champion's scores
test = customers.merge(scores, on="customer_id").query("split == 'test'")
test["offered"] = test["p_churn"] >= test["p_churn"].quantile(0.90)            # retention offer to the top 10%

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Who gets the offer? Selection rate by group

# TODO Compute the offer rate by nationality group, its ratio to the highest and the flag.
print("\nStep 1: Who gets the offer? Selection rate by group")

# %% 2. Look at outcomes too: of the people who really left, who got the offer?

# TODO Repeat the ratio among real leavers and print the leave rate by group.
print("\nStep 2: Look at outcomes too: of the people who really left, who got the offer?")

# %% 3. Reason codes: why this customer?

# TODO Fit a small scaled logistic model, multiply its weights by the customer's scaled values and print the top three positive reasons.
print("\nStep 3: Reason codes: why this customer?")
