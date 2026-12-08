"""Day 5 | Slide 13 | Three attacks on a fraud model: evasion, copying and poisoning (complete solution)."""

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

# %% 1. Evasion: the fraudster changes the payment until it slips through

print("\nStep 1: Evasion: the fraudster changes the payment until it slips through")
stolen = held_back[(held_back["is_fraud"] == 1) & (bank_risk >= cutoff) & (held_back["is_new_device"] == 1)].iloc[[0]]
tries = [("first try", {}),
         ("split into a smaller amount", {"amount_aed": stolen["amount_aed"].iloc[0] / 4}),
         ("...and use the victim's own phone", {"amount_aed": stolen["amount_aed"].iloc[0] / 4, "is_new_device": 0})]
for name, change in tries:
    risk = bank_model.predict_proba(stolen.assign(**change)[FEATURES])[0, 1]
    print(f"   {name:<36} risk {risk:6.1%}  {'HELD' if risk >= cutoff else 'gets through'}")

# %% 2. Copying: ask the model enough questions and build your own

print("\nStep 2: Copying: ask the model enough questions and build your own")
questions, test = held_back.iloc[:200_000], held_back.iloc[200_000:]
bank_holds = bank_model.predict_proba(test[FEATURES])[:, 1] >= cutoff
for asked in [100, 1_000, 50_000]:                   # what a rate limit allows the attacker to ask
    sample = questions.sample(asked, random_state=0)
    answers = bank_model.predict_proba(sample[FEATURES])[:, 1]
    copy = DecisionTreeRegressor(max_depth=10, random_state=0).fit(sample[FEATURES].fillna(-1), answers)
    copy_risk = copy.predict(test[FEATURES].fillna(-1))
    copy_holds = copy_risk >= np.quantile(copy_risk, 0.99)
    print(f"   after {asked:>6,} questions the copy agrees on {(copy_holds & bank_holds).sum() / bank_holds.sum():.0%} of the payments the bank would hold")

# %% 3. Poisoning: corrupt the answers the next model learns from

print("\nStep 3: Poisoning: corrupt the answers the next model learns from")
poisoned = train.copy()
frauds = poisoned.index[poisoned["is_fraud"] == 1]
poisoned.loc[np.random.default_rng(0).choice(frauds, len(frauds) * 6 // 10, replace=False), "is_fraud"] = 0   # 60% relabelled "genuine"
for name, rows in [("clean answers", train), ("poisoned answers", poisoned)]:
    model = HistGradientBoostingClassifier(random_state=0).fit(rows[FEATURES], rows["is_fraud"])
    risk = model.predict_proba(held_back[FEATURES])[:, 1]
    print(f"   trained on {name:<17} catches {recall_score(held_back['is_fraud'], risk >= np.quantile(risk, 0.99)):.0%} of fraud")
