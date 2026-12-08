"""Day 5 | Slide 12 | Data drift or concept drift (starter)."""

# %% Setup

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
before = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")                 # Apr-Sep 2025
after = pd.read_csv(ROOT / "data" / "card_transactions_prod_2025Q4.csv.gz")      # Oct-Nov 2025
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months", "customer_age"]
for rows in (before, after):                          # extra clues, used in step 3
    rows["hour"] = pd.to_datetime(rows["txn_ts"]).dt.hour
    rows["amount_vs_salary"] = rows["amount_aed"] / rows["customer_monthly_salary_aed"]
    rows["is_wallet"] = (rows["channel"] == "Digital_Wallet").astype(int)
    rows["is_online"] = (rows["channel"] == "E-Commerce").astype(int)
    rows["is_atm"] = (rows["channel"] == "ATM").astype(int)
    rows["is_abroad"] = (rows["merchant_country"] != "AE").astype(int)
october, november = after[after["txn_ts"] < "2025-11-01"], after[after["txn_ts"] >= "2025-11-01"]

def share_psi(expected, actual):                     # PSI for a column of categories
    e, a = expected.value_counts(normalize=True), actual.value_counts(normalize=True)
    names = e.index.union(a.index)
    e, a = e.reindex(names, fill_value=0).clip(1e-4), a.reindex(names, fill_value=0).clip(1e-4)
    return float(((a - e) * np.log(a / e)).sum())

def november_catch_rate(train_rows, clues):          # train, set the 1% cut-off on October, test on November
    model = HistGradientBoostingClassifier(random_state=0).fit(train_rows[clues], train_rows["is_fraud"])
    cutoff = np.quantile(model.predict_proba(october[clues])[:, 1], 0.99)
    return recall_score(november["is_fraud"], model.predict_proba(november[clues])[:, 1] >= cutoff)

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Data drift: what the payments look like has changed

# TODO Build the channel-share table for both periods and compute the PSI for categories.
print("\nStep 1: Data drift: what the payments look like has changed")

# %% 2. Concept drift: the same-looking payment now means something else

# TODO For each period, print the new-device and 3-D Secure shares among frauds.
print("\nStep 2: Concept drift: the same-looking payment now means something else")

# %% 3. Retrain: recent answers, and new clues

# TODO Compare November catch rates for the old model, a retrained model and a retrained model with new clues.
print("\nStep 3: Retrain: recent answers, and new clues")
