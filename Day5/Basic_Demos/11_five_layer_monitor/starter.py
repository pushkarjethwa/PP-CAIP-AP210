"""Day 5 | Slide 11 | Five-layer monitor (starter)."""

# %% Setup

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
before = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")                 # Apr-Sep 2025: training time
after = pd.read_csv(ROOT / "data" / "card_transactions_prod_2025Q4.csv.gz")      # Oct-Nov 2025: live traffic
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months", "customer_age"]
train, held_back = before.iloc[:1_000_000].sample(300_000, random_state=0), before.iloc[1_000_000:]
model = HistGradientBoostingClassifier(random_state=0).fit(train[FEATURES], train["is_fraud"])
cutoff = np.quantile(model.predict_proba(held_back[FEATURES])[:, 1], 0.99)      # hold the riskiest 1%

def psi(expected, actual, bins=10):                  # Population Stability Index: how far a column moved
    edges = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(expected.dropna(), edges)[0] / expected.notna().sum(), 1e-6, None)
    a = np.clip(np.histogram(actual.dropna(), edges)[0] / actual.notna().sum(), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Layers 1 and 2: is the service up, and is the data whole?

# TODO Time 300 single answers, compare the share missing and list channels the model has never seen.
print("\nStep 1: Layers 1 and 2: is the service up, and is the data whole?")

# %% 2. Layers 3 and 4: have the inputs or the scores moved?

# TODO Compute PSI for four inputs and the share of payments held.
print("\nStep 2: Layers 3 and 4: have the inputs or the scores moved?")

# %% 3. Layer 5, once the answers arrive, and the board

# TODO Compute the catch rate before and now, then print the five-line board.
print("\nStep 3: Layer 5, once the answers arrive, and the board")
