"""Day 5 | Slide 14 | Fairness checks and reason codes for the churn campaign (complete solution)."""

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

# %% 1. Who gets the offer? Selection rate by group

print("\nStep 1: Who gets the offer? Selection rate by group")
rate = test.groupby("nationality_group")["offered"].mean()
check = pd.DataFrame({"offered": rate.round(3), "vs_highest": (rate / rate.max()).round(2)})
check["flag"] = np.where(check["vs_highest"] < 0.8, "REVIEW (below 0.8)", "")
print(check.sort_values("vs_highest").to_string())

# %% 2. Look at outcomes too: of the people who really left, who got the offer?

print("\nStep 2: Look at outcomes too: of the people who really left, who got the offer?")
leavers = test[test["churned_6m"] == 1]
caught = leavers.groupby("nationality_group")["offered"].mean()
outcome = pd.DataFrame({"real_leavers": leavers.groupby("nationality_group").size(),
                        "offered": caught.round(3), "vs_highest": (caught / caught.max()).round(2)})
print(outcome.sort_values("vs_highest").to_string())
print(f"Leave rate by group: {test.groupby('nationality_group')['churned_6m'].mean().round(3).to_dict()}")

# %% 3. Reason codes: why this customer?

print("\nStep 3: Reason codes: why this customer?")
REASONS = {"complaints_12m": "{v:g} complaints in the last year", "digital_logins_30d": "only {v:g} app logins this month",
           "num_products": "only {v:g} products with the bank", "tenure_months": "only {v:g} months with the bank",
           "salary_transfer": "salary not paid into HGB"}
clues = list(REASONS)
train = customers.merge(scores, on="customer_id").query("split == 'train'")
scaler = StandardScaler().fit(train[clues])
explainer = LogisticRegression(max_iter=1000).fit(scaler.transform(train[clues]), train["churned_6m"])
person = test[test["offered"] & (test["complaints_12m"] > 0)].iloc[[0]]
push = pd.Series(explainer.coef_[0] * scaler.transform(person[clues])[0], index=clues)   # how far each clue pushes this score
print(person[["customer_id"] + clues].to_string(index=False))
print("Push per clue (+ raises risk):", {clue: round(float(w), 2) for clue, w in zip(clues, explainer.coef_[0])})
for clue in push[push > 0].nlargest(3).index:          # the three clues pushing this customer's risk up the most
    print("   reason:", REASONS[clue].format(v=person[clue].iloc[0]))
