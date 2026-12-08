"""Day 5 | Slide 3 | Pack it, fingerprint it, never open a stranger's pickle (starter)."""

# %% Setup

import hashlib
import json
import pickle
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz").sample(100_000, random_state=0)
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device", "card_tenure_months"]
OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Pack the whole kit in one file

# TODO Build the pipeline, fit it, save it with joblib and write the JSON label beside it.
print("\nStep 1: Pack the whole kit in one file")

# %% 2. Fingerprint it, then change one bit

# TODO Hash the saved bytes, flip one bit in a copy, hash the copy and compare.
print("\nStep 2: Fingerprint it, then change one bit")

# %% 3. Opening a pickle can run code

# TODO Write the Stranger class with __reduce__, pickle it, then load it and watch the message appear.
print("\nStep 3: Opening a pickle can run code")
