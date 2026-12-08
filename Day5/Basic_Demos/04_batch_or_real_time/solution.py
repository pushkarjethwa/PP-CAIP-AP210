"""Day 5 | Slide 4 | Batch or real time: same model, two ways to use it (complete solution)."""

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

# %% 1. Batch: score the whole quarter in one go

print("\nStep 1: Batch: score the whole quarter in one go")
start = time.perf_counter()
quarter["risk"] = model.predict_proba(quarter[FEATURES])[:, 1]
seconds = time.perf_counter() - start
print(f"Scored {len(quarter):,} payments in {seconds:.2f} s ({len(quarter) / seconds:,.0f} payments a second)")
print("Riskiest 3 for the morning report:")
print(quarter.nlargest(3, "risk")[["txn_id", "amount_aed", "channel", "risk"]].round(3).to_string(index=False))

# %% 2. Real time: one payment at a time, inside a time budget

print("\nStep 2: Real time: one payment at a time, inside a time budget")
waits = []
for i in range(1_000):                               # 1,000 shoppers tapping their cards, one by one
    start = time.perf_counter()
    model.predict_proba(quarter[FEATURES].iloc[[i]])
    waits.append((time.perf_counter() - start) * 1000)
p95 = np.percentile(waits, 95)
print(f"95 out of 100 answers came back within {p95:.2f} ms")
print(f"The card network allows about 150 ms in total, so the model uses {p95 / 150:.1%} of it")
