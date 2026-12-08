"""Day 5 | Slide 11 | A five-layer monitoring board for the fraud model, on two real months of traffic (complete solution)."""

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

# %% 1. Layers 1 and 2: is the service up, and is the data whole?

print("\nStep 1: Layers 1 and 2: is the service up, and is the data whole?")
start = time.perf_counter()
for i in range(300):
    model.predict_proba(after[FEATURES].iloc[[i]])
answer_ms = (time.perf_counter() - start) * 1000 / 300
missing_before, missing_after = before["merchant_risk_score"].isna().mean(), after["merchant_risk_score"].isna().mean()
new_channels = sorted(set(after["channel"]) - set(before["channel"]))
print(f"Average answer time: {answer_ms:.2f} ms")
print(f"merchant_risk_score missing: {missing_before:.1%} before, {missing_after:.1%} now")
print("Channels the model has never seen:", new_channels, f"({after['channel'].isin(new_channels).mean():.1%} of payments)")

# %% 2. Layers 3 and 4: have the inputs or the scores moved?

print("\nStep 2: Layers 3 and 4: have the inputs or the scores moved?")
drift = {col: psi(held_back[col], after[col]) for col in ["amount_aed", "distance_from_home_km", "customer_age", "card_tenure_months"]}
print("PSI by input:", {col: round(value, 3) for col, value in drift.items()})
after["risk"] = model.predict_proba(after[FEATURES])[:, 1]
print(f"Share of payments held: 1.0% expected, {(after['risk'] >= cutoff).mean():.2%} now")

# %% 3. Layer 5, once the answers arrive, and the board

print("\nStep 3: Layer 5, once the answers arrive, and the board")
caught_then = recall_score(held_back["is_fraud"], model.predict_proba(held_back[FEATURES])[:, 1] >= cutoff)
caught_now = recall_score(after["is_fraud"], after["risk"] >= cutoff)
board = [("1 Service health", answer_ms < 50, f"{answer_ms:.2f} ms per answer"),
         ("2 Data quality", missing_after - missing_before < 0.01 and not new_channels, f"{missing_after:.1%} risk scores missing; new channel {new_channels}"),
         ("3 Input drift", max(drift.values()) < 0.1, f"largest PSI {max(drift.values()):.3f}"),
         ("4 Score drift", abs((after["risk"] >= cutoff).mean() - 0.01) < 0.003, f"{(after['risk'] >= cutoff).mean():.2%} held"),
         ("5 Performance", caught_now > caught_then - 0.05, f"catches {caught_now:.0%} of fraud, was {caught_then:.0%}")]
for layer, ok, detail in board:
    print(f"{layer:<18} {'OK   ' if ok else 'ALERT'}  {detail}")
