"""Day 5 | Slide 2 | Train once, answer all day (starter)."""

# %% Setup

import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months", "customer_age"]

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Train once, from the past

# TODO Sample 300,000 past payments, fit a HistGradientBoostingClassifier on FEATURES and is_fraud, and time it.
print("\nStep 1: Train once, from the past")

# %% 2. Answer one new payment

# TODO Pick one new payment without the label, time 100 answers and print the average.
print("\nStep 2: Answer one new payment")

# %% 3. Where the work really is

# TODO Multiply the answer time by 30 million and compare it with the training time.
print("\nStep 3: Where the work really is")
