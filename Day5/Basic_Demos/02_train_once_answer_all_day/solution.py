"""Day 5 | Slide 2 | Train once, answer all day (complete solution)."""

# %% Setup

import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months", "customer_age"]

# %% 1. Train once, from the past

print("\nStep 1: Train once, from the past")
history = payments.sample(300_000, random_state=0)
start = time.perf_counter()
model = HistGradientBoostingClassifier(max_iter=300, early_stopping=False, random_state=0).fit(history[FEATURES], history["is_fraud"])
train_seconds = time.perf_counter() - start
print(f"Learned from {len(history):,} past payments, each with its answer (is_fraud), in {train_seconds:.1f} s")

# %% 2. Answer one new payment

print("\nStep 2: Answer one new payment")
new_payment = payments.loc[payments["channel"] == "E-Commerce", FEATURES].iloc[[0]]   # no is_fraud: nobody knows yet
start = time.perf_counter()
for _ in range(100):                                  # answer it 100 times and take the average
    risk = model.predict_proba(new_payment)[0, 1]
answer_ms = (time.perf_counter() - start) * 1000 / 100
print(new_payment.to_string(index=False))
print(f"Fraud risk {risk:.2%}, answered in {answer_ms:.2f} ms")

# %% 3. Where the work really is

print("\nStep 3: Where the work really is")
answers_per_month = 1_000_000 * 30                  # HGB scores about a million card payments a day
answer_seconds = answers_per_month * answer_ms / 1000
print(f"Training:  1 run a month, about {train_seconds:.1f} s of work")
print(f"Answering: {answers_per_month:,} answers a month, about {answer_seconds / 3600:.1f} hours of work")
print(f"Answering is about {answer_seconds / train_seconds:,.0f} times more work than training")
