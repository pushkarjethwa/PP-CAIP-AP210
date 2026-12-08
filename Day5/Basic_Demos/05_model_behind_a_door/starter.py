"""Day 5 | Slide 5 | Model behind a door (starter)."""

# %% Setup

import warnings

warnings.filterwarnings("ignore")                    # keep library notices out of the class demo

from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
history = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz").sample(200_000, random_state=0)
FEATURES = ["amount_aed", "distance_from_home_km", "customer_age"]
model = HistGradientBoostingClassifier(random_state=0).fit(history[FEATURES], history["is_fraud"])
model_calls = 0

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Build the door: a contract for every request

# TODO Write the Payment contract, the /health and /v1/score endpoints, and a TestClient.
print("\nStep 1: Build the door: a contract for every request")

# %% 2. Knock with a good request

# TODO Post one valid payment to /v1/score and print the reply.
print("\nStep 2: Knock with a good request")

# %% 3. Knock with bad requests

# TODO Post three broken requests, print each status and reason, then the model-call count.
print("\nStep 3: Knock with bad requests")
