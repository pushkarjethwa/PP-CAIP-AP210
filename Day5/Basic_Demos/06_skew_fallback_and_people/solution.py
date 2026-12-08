"""Day 5 | Slide 6 | The model is one part of the system: skew, fallback rules and people (complete solution)."""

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

# %% 1. Training-serving skew: same payment, a different recipe

print("\nStep 1: Training-serving skew: same payment, a different recipe")
def serving_recipe(df):                              # the app team rebuilt it from a spec, using YEARLY salary
    return df.assign(amount_vs_salary=df["amount_aed"] / (df["customer_monthly_salary_aed"] * 12))

right = model.predict_proba(training_recipe(today)[FEATURES])[:, 1] >= cutoff
wrong = model.predict_proba(serving_recipe(today)[FEATURES])[:, 1] >= cutoff
print(f"Alerts with the training recipe: {right.sum():,}")
print(f"Alerts with the serving recipe:  {wrong.sum():,}")
print(f"Frauds caught: {today['is_fraud'][right].sum()} vs {today['is_fraud'][wrong].sum()} (out of {today['is_fraud'].sum()})")

# %% 2. A fallback rule for when the model is down

print("\nStep 2: A fallback rule for when the model is down")
def decide(payment, model_is_up=True):
    try:
        if not model_is_up:
            raise ConnectionError("model service not answering")
        risk = model.predict_proba(training_recipe(payment)[FEATURES])[0, 1]
        return ("HOLD" if risk >= cutoff else "APPROVE"), "model"
    except ConnectionError as problem:
        print("   logged:", problem)
        return ("HOLD" if payment["amount_aed"].iloc[0] > 5_000 else "APPROVE"), "fallback rule"

one = today[today["amount_aed"] > 5_000].iloc[[0]]   # a genuine big purchase
print("Model up:  ", decide(one))
print("Model down:", decide(one, model_is_up=False))

# %% 3. People decide the unclear middle

print("\nStep 3: People decide the unclear middle")
risk = pd.Series(model.predict_proba(training_recipe(today)[FEATURES])[:, 1])
auto_hold, to_person = (risk >= 0.5).sum(), ((risk >= cutoff) & (risk < 0.5)).sum()
print(f"Of {len(today):,} payments: {auto_hold} held automatically, {to_person} sent to a fraud analyst, the rest approved")
