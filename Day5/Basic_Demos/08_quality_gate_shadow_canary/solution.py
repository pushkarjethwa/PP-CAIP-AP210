"""Day 5 | Slide 8 | CI/CD for ML: a quality gate written as code, then shadow and canary (complete solution)."""

# %% Setup

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
payments["amount_vs_salary"] = payments["amount_aed"] / payments["customer_monthly_salary_aed"]
payments["home_emirate_code"] = payments["customer_home_emirate"].astype("category").cat.codes
train, check = payments.iloc[:1_000_000].sample(300_000, random_state=0), payments.iloc[1_000_000:]
CHAMPION = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device", "is_3ds_authenticated"]
FORBIDDEN = {"home_emirate_code", "customer_id"}      # policy: no stand-ins for where people come from, no IDs
OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

def train_on(features):
    return HistGradientBoostingClassifier(random_state=0).fit(train[features], train["is_fraud"]), features

champion = train_on(CHAMPION)

# %% 1. The quality gate: policy written as code

print("\nStep 1: The quality gate: policy written as code")
def quality_gate(candidate):
    model, features = candidate
    pr_auc = average_precision_score(check["is_fraud"], model.predict_proba(check[features])[:, 1])
    start = time.perf_counter()
    for i in range(200):
        model.predict_proba(check[features].iloc[[i]])
    answer_ms = (time.perf_counter() - start) * 1000 / 200
    checks = {"PR-AUC at least 0.30": round(pr_auc, 3) >= 0.30,
              "answers within 50 ms": answer_ms <= 50,
              "no forbidden features": not FORBIDDEN & set(features)}
    return {"decision": "PASS" if all(checks.values()) else "FAIL", "pr_auc": round(pr_auc, 3),
            "answer_ms": round(answer_ms, 2), "checks": checks}

print("Champion:", json.dumps(quality_gate(champion), indent=2))

# %% 2. Two challengers knock on the gate

print("\nStep 2: Two challengers knock on the gate")
sneaky = train_on(CHAMPION + ["home_emirate_code"])
honest = train_on(CHAMPION + ["amount_vs_salary"])
for name, candidate in [("with home emirate", sneaky), ("with amount vs salary", honest)]:
    verdict = quality_gate(candidate)
    print(f"   {name}: {verdict['decision']}  (PR-AUC {verdict['pr_auc']}, failed: {[c for c, ok in verdict['checks'].items() if not ok]})")
(OUT / "gate_evidence.json").write_text(json.dumps(quality_gate(honest), indent=2))
print("Saved demo_output/gate_evidence.json to attach to the change ticket")

# %% 3. Shadow first, then canary

print("\nStep 3: Shadow first, then canary")
live = check.sample(10_000, random_state=1)
def holds(candidate):
    model, features = candidate
    risk = model.predict_proba(live[features])[:, 1]
    return risk >= np.quantile(risk, 0.99)            # each model holds its riskiest 1%

old, new = holds(champion), holds(honest)
print(f"Shadow: the old model decides all {len(live):,}. The new one only records its answers.")
print(f"   They disagree on {(old != new).sum()} payments; the team checks those before switching.")
canary = np.random.default_rng(0).random(len(live)) < 0.05
decisions = np.where(canary, new, old)
print(f"Canary: the new model decides {canary.sum()} payments (5%), the old model decides {(~canary).sum()}.")
print(f"   Frauds held in these {len(live):,} payments: {live['is_fraud'][decisions].sum()} of {live['is_fraud'].sum()}")
