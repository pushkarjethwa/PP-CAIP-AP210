"""Day 5 | Slide 8 | Quality gate, shadow and canary (starter)."""

# %% Setup

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
payments["amount_vs_salary"] = payments["amount_aed"] / payments["customer_monthly_salary_aed"]
payments["home_emirate_code"] = payments["customer_home_emirate"].astype("category").cat.codes
train, check = payments.iloc[:1_000_000].sample(300_000, random_state=0), payments.iloc[1_000_000:]
CHAMPION = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device", "is_3ds_authenticated"]
FORBIDDEN = {"home_emirate_code", "customer_id"}      # policy: no stand-ins for where people come from, no IDs
OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

def train_on(features):
    return HistGradientBoostingClassifier(random_state=0).fit(train[features], train["is_fraud"]), features

champion = train_on(CHAMPION)

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. The quality gate: policy written as code

# TODO Write quality_gate() with the three checks, returning PASS or FAIL, and run it on the champion.
print("\nStep 1: The quality gate: policy written as code")

# %% 2. Two challengers knock on the gate

# TODO Train both challengers, run the gate on each and save the passing one's result as JSON.
print("\nStep 2: Two challengers knock on the gate")

# %% 3. Shadow first, then canary

# TODO Compare both models' holds in shadow, then route 5% of payments to the new model.
print("\nStep 3: Shadow first, then canary")
