"""Day 5 | Slide 6 | Skew, fallback and people (starter)."""

# %% Setup

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
history, today = payments.iloc[:1_000_000], payments.iloc[-100_000:]
FEATURES = ["amount_vs_salary", "distance_from_home_km", "is_new_device", "merchant_risk_score"]

def training_recipe(df):                             # the data science team's recipe
    return df.assign(amount_vs_salary=df["amount_aed"] / df["customer_monthly_salary_aed"])

model = HistGradientBoostingClassifier(random_state=0).fit(training_recipe(history)[FEATURES], history["is_fraud"])
cutoff = pd.Series(model.predict_proba(training_recipe(history)[FEATURES])[:, 1]).quantile(0.99)   # alert the riskiest 1%

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Training-serving skew: same payment, a different recipe

# TODO Write the serving recipe with yearly salary, then compare alerts and frauds caught.
print("\nStep 1: Training-serving skew: same payment, a different recipe")

# %% 2. A fallback rule for when the model is down

# TODO Wrap the model call in try/except and fall back to an amount rule.
print("\nStep 2: A fallback rule for when the model is down")

# %% 3. People decide the unclear middle

# TODO Count payments with risk of 0.5 or more, and those between the cut-off and 0.5.
print("\nStep 3: People decide the unclear middle")
