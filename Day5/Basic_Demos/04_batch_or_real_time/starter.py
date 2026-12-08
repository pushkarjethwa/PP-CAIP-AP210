"""Day 5 | Slide 4 | Batch or real time (starter)."""

# %% Setup

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
history = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz").sample(300_000, random_state=0)
quarter = pd.read_csv(ROOT / "data" / "card_transactions_prod_2025Q4.csv.gz")   # Oct-Nov 2025
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months", "customer_age"]
model = HistGradientBoostingClassifier(random_state=0).fit(history[FEATURES], history["is_fraud"])

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Batch: score the whole quarter in one go

# TODO Score every payment in the quarter at once, time it and show the three riskiest.
print("\nStep 1: Batch: score the whole quarter in one go")

# %% 2. Real time: one payment at a time, inside a time budget

# TODO Score 1,000 payments one at a time, record each wait and print the 95th percentile.
print("\nStep 2: Real time: one payment at a time, inside a time budget")
