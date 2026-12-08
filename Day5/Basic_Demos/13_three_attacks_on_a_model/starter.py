"""Day 5 | Slide 13 | Three attacks on a model (starter)."""

# %% Setup

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score
from sklearn.tree import DecisionTreeRegressor

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
train, held_back = payments.iloc[:1_000_000].sample(300_000, random_state=0), payments.iloc[1_000_000:]
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months"]
bank_model = HistGradientBoostingClassifier(random_state=0).fit(train[FEATURES], train["is_fraud"])
bank_risk = bank_model.predict_proba(held_back[FEATURES])[:, 1]
cutoff = np.quantile(bank_risk, 0.99)                 # the bank holds its riskiest 1%

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Evasion: the fraudster changes the payment until it slips through

# TODO Take one caught fraud and rescore it after each change.
print("\nStep 1: Evasion: the fraudster changes the payment until it slips through")

# %% 2. Copying: ask the model enough questions and build your own

# TODO For 100, 1,000 and 50,000 questions, train a decision tree on the answers and compare holds.
print("\nStep 2: Copying: ask the model enough questions and build your own")

# %% 3. Poisoning: corrupt the answers the next model learns from

# TODO Flip 60% of the fraud labels to 0, retrain and compare catch rates.
print("\nStep 3: Poisoning: corrupt the answers the next model learns from")
